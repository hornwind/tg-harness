package ctxbuild

import (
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

// --- Cycle 8: CommitCompaction skills-reminder prepend ---

func TestCommitCompaction_SkillsReminderPrepend(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("1010")
	bkt := bktRaw.(*MockContextBucket)
	storeNHistory(t, bkt, 10)

	m := newCompactionManager(repo, WithSkillsReminder("REMEMBER YOUR SKILLS"))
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
		t.Fatal("no messages stored")
	}
	if stored[0].Role != "system" {
		t.Errorf("first message Role = %q, want %q", stored[0].Role, "system")
	}
	if stored[0].Username != "system_reminder" {
		t.Errorf("first message Username = %q, want %q", stored[0].Username, "system_reminder")
	}
	if stored[0].Text != "REMEMBER YOUR SKILLS" {
		t.Errorf("first message Text = %q, want %q", stored[0].Text, "REMEMBER YOUR SKILLS")
	}
}

// --- Cycle 9: CommitCompaction persisted-skills re-injection with dedup ---

func TestCommitCompaction_PersistedSkillsDedup(t *testing.T) {
	marker := "<loaded_skill name=\"improved-thinking\">"

	// Build a plan manually so the tail carries an existing skill marker.
	tailWithMarker := []*models.Message{
		{Role: "user", Text: fmt.Sprintf("msg with %s inline", marker)},
		{Role: "assistant", Text: "ok"},
	}
	planWithMarker := &CompactionPlan{
		ChatID:     1011,
		Head:       []*models.Message{{Role: "user", Text: "head"}},
		Tail:       tailWithMarker,
		Percentage: 50,
	}

	t.Run("marker_present_skipped", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("1011")
		bkt := bktRaw.(*MockContextBucket)
		storeNHistory(t, bkt, 4)
		m := newCompactionManager(repo,
			WithPersistedSkills([]string{"improved-thinking"}),
			WithSkillsContent(map[string]string{"improved-thinking": "CONTENT"}),
		)
		if err := m.CommitCompaction(t.Context(), 1011, "s", planWithMarker); err != nil {
			t.Fatalf("CommitCompaction: %v", err)
		}
		stored, _ := bkt.GetCurrentContext("")
		count := 0
		for _, msg := range stored {
			if strings.Contains(msg.Text, marker) && strings.Contains(msg.Text, "</loaded_skill>") {
				count++
			}
		}
		if count != 0 {
			t.Errorf("expected marker-bearing skill injection to be skipped, found %d full injected skill messages", count)
		}
	})

	t.Run("missing_content_skipped", func(t *testing.T) {
		repo2 := NewMockRepository()
		bkt2Raw, _ := repo2.GetCtxBucket("1012")
		bkt2 := bkt2Raw.(*MockContextBucket)
		storeNHistory(t, bkt2, 4)
		logger, obs := newTestLogger()
		m := &manager{
			repo:   repo2,
			opts:   defaultOptions(),
			logger: logger,
		}
		m.opts.PersistedSkills = []string{"no-such-skill"}

		plan := &CompactionPlan{
			ChatID: 1012,
			Head:   []*models.Message{{Role: "user", Text: "h"}},
			Tail:   []*models.Message{{Role: "user", Text: "t"}},
		}
		if err := m.CommitCompaction(t.Context(), 1012, "s", plan); err != nil {
			t.Fatalf("CommitCompaction: %v", err)
		}
		if !hasLogMessage(obs.All(), "skill content not found") {
			t.Errorf("expected Warn about missing skill content; logs: %v", obs.All())
		}
	})

	t.Run("happy_path_injected", func(t *testing.T) {
		repo3 := NewMockRepository()
		bkt3Raw, _ := repo3.GetCtxBucket("1013")
		bkt3 := bkt3Raw.(*MockContextBucket)
		storeNHistory(t, bkt3, 4)

		m := newCompactionManager(repo3,
			WithPersistedSkills([]string{"improved-thinking"}),
			WithSkillsContent(map[string]string{"improved-thinking": "THINK HARDER"}),
		)
		plan := &CompactionPlan{
			ChatID: 1013,
			Head:   []*models.Message{{Role: "user", Text: "h"}},
			Tail:   []*models.Message{{Role: "user", Text: "t"}},
		}
		if err := m.CommitCompaction(t.Context(), 1013, "s", plan); err != nil {
			t.Fatalf("CommitCompaction: %v", err)
		}
		stored, _ := bkt3.GetCurrentContext("")
		foundInjection := false
		for _, msg := range stored {
			if strings.Contains(msg.Text, marker) && strings.Contains(msg.Text, "THINK HARDER") {
				foundInjection = true
			}
		}
		if !foundInjection {
			t.Errorf("expected persisted skill to be injected into stored context")
		}
	})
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

// --- Cycle 12: CommitCompaction writes rules_sha LAST -- partial-failure test ---

func TestCommitCompaction_RulesSHAWrittenLast(t *testing.T) {
	t.Run("store_failure_skips_sha", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("1016")
		bkt := bktRaw.(*MockContextBucket)
		storeNHistory(t, bkt, 6)

		m := newCompactionManager(repo)
		plan, err := m.PrepareCompaction(t.Context(), 1016, 50)
		if err != nil {
			t.Fatalf("PrepareCompaction: %v", err)
		}

		// Flip StoreAndSwitchContext to fail AFTER PrepareCompaction ran.
		bkt.SetErrorOnClear(true)

		err = m.CommitCompaction(t.Context(), 1016, "summary", plan)
		if err == nil {
			t.Fatal("expected storeError from StoreAndSwitchContext, got nil")
		}
		if !strings.Contains(err.Error(), "StoreAndSwitchContext") {
			t.Errorf("error does not name StoreAndSwitchContext: %v", err)
		}

		// SHA must NOT have been written because the failure aborted before Step 8.
		sha, getErr := bkt.Get(KeyRulesSHA)
		if getErr == nil && len(sha) > 0 {
			t.Errorf("KeyRulesSHA was written despite store failure (must be LAST)")
		}
	})

	t.Run("happy_path_sha_written", func(t *testing.T) {
		rulesDir := t.TempDir()
		writeRule(t, rulesDir, "r1.md", "rule content")

		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("1017")
		bkt := bktRaw.(*MockContextBucket)
		storeNHistory(t, bkt, 6)

		m := newCompactionManager(repo, WithRulesDir(rulesDir))
		plan, err := m.PrepareCompaction(t.Context(), 1017, 50)
		if err != nil {
			t.Fatalf("PrepareCompaction: %v", err)
		}

		if err := m.CommitCompaction(t.Context(), 1017, "summary", plan); err != nil {
			t.Fatalf("CommitCompaction: %v", err)
		}

		sha, err := bkt.Get(KeyRulesSHA)
		if err != nil {
			t.Fatalf("KeyRulesSHA not written on happy path: %v", err)
		}
		wantSHA := computeRulesSHA([]Rule{{Name: "r1", Content: "rule content"}})
		if string(sha) != wantSHA {
			t.Errorf("KeyRulesSHA = %q, want %q", string(sha), wantSHA)
		}
	})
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
	inner.StoreAndSwitchContext("",
		[]*models.Message{{Role: "user", Text: "history"}})
	// Pre-seed a stale SHA so Build's SHA gate detects a mismatch and returns
	// PendingCompaction on the first call.
	if err := inner.Set(KeyRulesSHA, []byte("stale-sha-stale-sha-stale-sha-stale-sh")); err != nil {
		t.Fatalf("seed stale SHA: %v", err)
	}

	m := newCompactionManager(repo, WithRulesDir(rulesDir))

	const N = 5
	var wg sync.WaitGroup
	var storeCount atomic.Int64
	for range N {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ctx := context.Background()
			result, err := m.Build(ctx, 1018, nil)
			if err != nil {
				t.Errorf("Build error: %v", err)
				return
			}
			if result.Status == BuildStatusPendingCompaction {
				// Simulate the caller path: summarize head, then commit.
				if err := m.CommitCompaction(ctx, 1018, "summary",
					result.PendingCompaction); err != nil {
					t.Errorf("CommitCompaction error: %v", err)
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
		t.Errorf("len(Head) = %d, want 8", len(plan.Head))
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

	// pinned_memory must still be set even for empty history.
	bktRaw, _ := repo.GetCtxBucket("1020")
	bkt := bktRaw.(*MockContextBucket)
	got, _ := bkt.Get(KeyPinnedMemory)
	if string(got) != "memory" {
		t.Errorf("KeyPinnedMemory = %q, want %q", string(got), "memory")
	}
}
