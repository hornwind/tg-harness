package ctxwiring

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"

	"go.uber.org/zap/zapcore"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// --- in-memory repository mock (mirrors the semantics of the established
// mocks in pkg/ctxbuild/mocks_test.go and msghandler/handlers_test.go) ---

type testContextBucket struct {
	mu       sync.RWMutex
	messages map[string][]*models.Message
	data     map[string][]byte
}

func newTestContextBucket() *testContextBucket {
	return &testContextBucket{
		messages: make(map[string][]*models.Message),
		data:     make(map[string][]byte),
	}
}

func (b *testContextBucket) CreateNestedBucket(bucketName string) error {
	return nil
}

func (b *testContextBucket) StoreMessages(prefix string, messages []models.Message) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	for i := range messages {
		msgCopy := messages[i]
		b.messages[prefix] = append(b.messages[prefix], &msgCopy)
	}
	return nil
}

func (b *testContextBucket) GetCurrentContext(prefix string) ([]*models.Message, error) {
	b.mu.RLock()
	defer b.mu.RUnlock()
	if msgs, exists := b.messages[prefix]; exists {
		result := make([]*models.Message, len(msgs))
		copy(result, msgs)
		return result, nil
	}
	return []*models.Message{}, nil
}

func (b *testContextBucket) StoreAndSwitchContext(prefix string, ctxMsgs []*models.Message) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.messages[prefix] = make([]*models.Message, len(ctxMsgs))
	copy(b.messages[prefix], ctxMsgs)
	return nil
}

func (b *testContextBucket) GetLastMessage(prefix string) (*models.Message, error) {
	b.mu.RLock()
	defer b.mu.RUnlock()
	if msgs, exists := b.messages[prefix]; exists && len(msgs) > 0 {
		return msgs[len(msgs)-1], nil
	}
	return nil, fmt.Errorf("no messages found for prefix %q", prefix)
}

func (b *testContextBucket) ShrinkTo(prefix string, keepLastN int) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	if msgs, exists := b.messages[prefix]; exists && len(msgs) > keepLastN {
		b.messages[prefix] = msgs[len(msgs)-keepLastN:]
	}
	return nil
}

func (b *testContextBucket) Set(key string, value []byte) error {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.data[key] = value
	return nil
}

func (b *testContextBucket) Get(key string) ([]byte, error) {
	b.mu.RLock()
	defer b.mu.RUnlock()
	if value, exists := b.data[key]; exists {
		return value, nil
	}
	return nil, fmt.Errorf("key not found: %s", key)
}

type testRepository struct {
	mu      sync.RWMutex
	buckets map[string]*testContextBucket
}

func newTestRepository() *testRepository {
	return &testRepository{buckets: make(map[string]*testContextBucket)}
}

func (r *testRepository) CreateBucket(bucketName string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.buckets[bucketName] = newTestContextBucket()
	return nil
}

func (r *testRepository) DeleteBucket(bucketName string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	delete(r.buckets, bucketName)
	return nil
}

func (r *testRepository) InitContextBucket(ctxBucketName string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if _, exists := r.buckets[ctxBucketName]; !exists {
		r.buckets[ctxBucketName] = newTestContextBucket()
	}
	return nil
}

func (r *testRepository) GetCtxBucket(ctxBucketName string) (models.ContextBucket, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if bucket, exists := r.buckets[ctxBucketName]; exists {
		return bucket, nil
	}
	r.buckets[ctxBucketName] = newTestContextBucket()
	return r.buckets[ctxBucketName], nil
}

func (r *testRepository) GetRunBucket(ctxBucketName string) (models.RunBucket, error) {
	return nil, fmt.Errorf("test repository does not implement run buckets")
}

func (r *testRepository) GetBuckets() ([]string, error) {
	r.mu.RLock()
	defer r.mu.RUnlock()
	buckets := make([]string, 0, len(r.buckets))
	for name := range r.buckets {
		buckets = append(buckets, name)
	}
	return buckets, nil
}

func (r *testRepository) GetTgBuckets() ([]string, error) {
	return r.GetBuckets()
}

func (r *testRepository) Close() {}

var (
	_ models.Repository    = (*testRepository)(nil)
	_ models.ContextBucket = (*testContextBucket)(nil)
)

// --- shared test helpers ---

// setupTestConfig installs a minimal global config with a real system prompt
// file on disk, restoring the previous config on cleanup.
func setupTestConfig(t *testing.T) {
	t.Helper()
	promptFile := filepath.Join(t.TempDir(), "prompt.txt")
	if err := os.WriteFile(promptFile, []byte("TEST-SYSTEM-PROMPT"), 0644); err != nil {
		t.Fatalf("write prompt file: %v", err)
	}
	prev := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: promptFile,
		CharacterName:            "test-bot",
	})
	t.Cleanup(func() { config.SetConfig(prev) })
}

// pinAlwaysLoadedSkills sets the always-loaded list on the currently
// installed test config. Restoration is inherited from whichever setup
// helper installed (and will restore) that config.
func pinAlwaysLoadedSkills(t *testing.T, names ...string) {
	t.Helper()
	config.GetConfig().AlwaysLoadedSkills = names
}

// seedSkills points the skills singleton loader at a temp dir holding one
// skill per map entry (name -> body marker) and rescans. The loader's
// previous directory is restored on cleanup.
func seedSkills(t *testing.T, skillBodies map[string]string) {
	t.Helper()
	dir := t.TempDir()
	for name, body := range skillBodies {
		skillDir := filepath.Join(dir, name)
		if err := os.MkdirAll(skillDir, 0755); err != nil {
			t.Fatalf("mkdir skill %s: %v", name, err)
		}
		content := fmt.Sprintf("---\nname: %s\ndescription: test skill %s\n---\n\n%s\n", name, name, body)
		if err := os.WriteFile(filepath.Join(skillDir, "SKILL.md"), []byte(content), 0644); err != nil {
			t.Fatalf("write skill %s: %v", name, err)
		}
	}
	loader := skills.GetLoader()
	prevDir := loader.SkillsDir
	loader.SkillsDir = dir
	if err := loader.Scan(); err != nil {
		t.Fatalf("skill scan: %v", err)
	}
	t.Cleanup(func() {
		loader.SkillsDir = prevDir
		if err := loader.Scan(); err != nil {
			t.Errorf("restore skill scan: %v", err)
		}
	})
}

// seedHistory replaces the stored conversation history for chatID.
func seedHistory(t *testing.T, repo *testRepository, chatID string, msgs ...*models.Message) {
	t.Helper()
	bktRaw, err := repo.GetCtxBucket(chatID)
	if err != nil {
		t.Fatalf("GetCtxBucket: %v", err)
	}
	if err := bktRaw.StoreAndSwitchContext("", msgs); err != nil {
		t.Fatalf("StoreAndSwitchContext: %v", err)
	}
}

// msgText concatenates the text parts of a MessageContent.
func msgText(mc llms.MessageContent) string {
	var sb strings.Builder
	for _, part := range mc.Parts {
		if tp, ok := part.(llms.TextContent); ok {
			sb.WriteString(tp.Text)
		}
	}
	return sb.String()
}

// --- tests ---

func TestNewManager_PersistedSkillContentAppears(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{"improved-thinking": "PERSISTED-CONTENT-MARKER"})
	pinAlwaysLoadedSkills(t, "improved-thinking")

	repo := newTestRepository()
	seedHistory(t, repo, "42", &models.Message{Role: "user", Text: "hello"})

	mgr := NewManager(repo, false, requeststate.ScopeSubagentLeaf)
	res, err := mgr.Build(t.Context(), 42)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if res.Status != ctxbuild.BuildStatusReady {
		t.Fatalf("Status = %s, want %s", res.Status, ctxbuild.BuildStatusReady)
	}

	var flat strings.Builder
	for _, mc := range res.Messages {
		fmt.Fprintf(&flat, "%s\n---\n", msgText(mc))
	}
	if !strings.Contains(flat.String(), "<loaded_skill name=\"improved-thinking\">") {
		t.Errorf("built context missing loaded_skill wrapper:\n%s", flat.String())
	}
	if !strings.Contains(flat.String(), "PERSISTED-CONTENT-MARKER") {
		t.Errorf("built context missing persisted skill content:\n%s", flat.String())
	}
}

func TestNewManager_PersistedSkillLoadFailureSkips(t *testing.T) {
	setupTestConfig(t)
	// Empty skills dir plus a config name that is not on disk: GetSkill
	// fails with not-found, exercising the skip-with-warning path.
	seedSkills(t, map[string]string{})
	pinAlwaysLoadedSkills(t, "missing-skill")

	// The skip warning fires during Manager construction, not Build.
	obs := captureWiringLogs(t)

	repo := newTestRepository()
	seedHistory(t, repo, "43", &models.Message{Role: "user", Text: "hello"})

	mgr := NewManager(repo, false, requeststate.ScopeSubagentLeaf)
	res, err := mgr.Build(t.Context(), 43)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if res.Status != ctxbuild.BuildStatusReady {
		t.Fatalf("Status = %s, want %s", res.Status, ctxbuild.BuildStatusReady)
	}

	for _, mc := range res.Messages {
		if strings.Contains(msgText(mc), "<loaded_skill name=") {
			t.Errorf("loaded_skill message present despite skill load failure:\n%s", msgText(mc))
		}
	}
	warned := false
	for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
		if !strings.Contains(e.Message, "failed to load persisted skill for context injection, skipping") {
			continue
		}
		for _, f := range e.Context {
			if f.Key == "skillName" && f.String == "missing-skill" {
				warned = true
			}
		}
	}
	if !warned {
		t.Errorf("the skip must be warned about with skillName=missing-skill; warn entries: %v",
			obs.FilterLevelExact(zapcore.WarnLevel).All())
	}
}

func TestNewManager_ParityWithMsghandlerWiring(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{"improved-thinking": "PERSISTED-CONTENT-MARKER"})
	pinAlwaysLoadedSkills(t, "improved-thinking")

	repo := newTestRepository()
	seedHistory(t, repo, "44", &models.Message{Role: "user", Text: "PARITY-HISTORY-MARKER"})

	// Snapshot of the previous inline wiring from msghandler's context.go:
	// identical option set, persisted-skills map always empty (the shadowing
	// bug made the loading loop dead code), merkle flag off so Build performs
	// no bucket writes and both managers read identical state.
	agentMeta := agents.GetLoader().GetMeta()
	availableAgents := agents.FormatAgentsMetadata(agentMeta)
	skillMeta := skills.GetLoader().GetMeta()
	skillsList := skills.FormatSkillsMetadata(skillMeta)
	skillReminderMsg, err := skills.RenderSkillsReminder(skills.GetLoader().SkillsDir, skillsList)
	if err != nil {
		t.Fatalf("RenderSkillsReminder: %v", err)
	}

	oldManager := ctxbuild.New(
		repo,
		ctxbuild.WithArchiveDir("./archive"),
		ctxbuild.WithSystemPromptPath(config.GetConfig().MainSystemPromptFilePath),
		ctxbuild.WithCharacterName(config.GetConfig().CharacterName),
		ctxbuild.WithRulesDir("./rules"),
		ctxbuild.WithAvailableAgents(availableAgents),
		ctxbuild.WithSkillsReminder(skillReminderMsg),
		ctxbuild.WithPersistedSkillsContent(map[string]string{}),
		ctxbuild.WithEnableMerkleCompaction(false),
	)
	newManager := NewManager(repo, false, requeststate.ScopeSubagentLeaf)

	oldRes, err := oldManager.Build(t.Context(), 44)
	if err != nil {
		t.Fatalf("old wiring Build error: %v", err)
	}
	newRes, err := newManager.Build(t.Context(), 44)
	if err != nil {
		t.Fatalf("ctxwiring Build error: %v", err)
	}
	if oldRes.Status != ctxbuild.BuildStatusReady || newRes.Status != ctxbuild.BuildStatusReady {
		t.Fatalf("statuses = %s / %s, want both %s", oldRes.Status, newRes.Status, ctxbuild.BuildStatusReady)
	}

	// The only tolerated difference is the persisted loaded-skill message,
	// which the fixed wiring now emits. Strip it and require exact identity.
	const loadedSkillPrefix = "<loaded_skill name=\"improved-thinking\">"
	loadedSkillCount := 0
	stripped := make([]llms.MessageContent, 0, len(newRes.Messages))
	for _, mc := range newRes.Messages {
		if strings.HasPrefix(msgText(mc), loadedSkillPrefix) {
			loadedSkillCount++
			continue
		}
		stripped = append(stripped, mc)
	}
	if loadedSkillCount != 1 {
		t.Fatalf("ctxwiring output contains %d loaded_skill messages, want exactly 1", loadedSkillCount)
	}

	if len(stripped) != len(oldRes.Messages) {
		t.Fatalf("message count mismatch after stripping loaded_skill: old=%d new=%d",
			len(oldRes.Messages), len(stripped))
	}
	for i := range stripped {
		if stripped[i].Role != oldRes.Messages[i].Role {
			t.Errorf("message %d role mismatch: old=%s new=%s", i, oldRes.Messages[i].Role, stripped[i].Role)
		}
		if msgText(stripped[i]) != msgText(oldRes.Messages[i]) {
			t.Errorf("message %d text mismatch:\nold: %q\nnew: %q", i, msgText(oldRes.Messages[i]), msgText(stripped[i]))
		}
	}
}

func TestNewManager_EmptyAlwaysLoadedSkills_NoInjection(t *testing.T) {
	runBuild := func(t *testing.T) {
		t.Helper()
		repo := newTestRepository()
		seedHistory(t, repo, "46", &models.Message{Role: "user", Text: "hello"})

		mgr := NewManager(repo, false, requeststate.ScopeSubagentLeaf)
		res, err := mgr.Build(t.Context(), 46)
		if err != nil {
			t.Fatalf("Build error: %v", err)
		}
		if res.Status != ctxbuild.BuildStatusReady {
			t.Fatalf("Status = %s, want %s", res.Status, ctxbuild.BuildStatusReady)
		}
		for _, mc := range res.Messages {
			if strings.Contains(msgText(mc), "<loaded_skill name=") {
				t.Errorf("loaded_skill message present despite empty always-loaded list:\n%s", msgText(mc))
			}
		}
	}

	t.Run("zero value", func(t *testing.T) {
		// The setup config leaves the field unset (nil slice); a nil slice
		// iterates zero times.
		setupTestConfig(t)
		seedSkills(t, map[string]string{})
		runBuild(t)
	})

	t.Run("explicit empty list", func(t *testing.T) {
		setupTestConfig(t)
		seedSkills(t, map[string]string{})
		// Set directly rather than via a zero-arg pinAlwaysLoadedSkills
		// call: the zero-arg variadic form passes nil, which would collapse
		// this subtest into the zero-value one. Nil and empty must behave
		// identically because consumers only iterate.
		config.GetConfig().AlwaysLoadedSkills = []string{}
		runBuild(t)
	})
}

func TestNewManager_AlwaysLoadedSkills_DuplicateNamesCollapse(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{"alpha": "ALPHA-CONTENT"})
	pinAlwaysLoadedSkills(t, "alpha", "alpha")

	repo := newTestRepository()
	seedHistory(t, repo, "47", &models.Message{Role: "user", Text: "hello"})

	mgr := NewManager(repo, false, requeststate.ScopeSubagentLeaf)
	res, err := mgr.Build(t.Context(), 47)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}

	wrapperCount := 0
	for _, mc := range res.Messages {
		if strings.HasPrefix(msgText(mc), "<loaded_skill name=\"alpha\">") {
			wrapperCount++
		}
	}
	if wrapperCount != 1 {
		t.Fatalf("found %d loaded_skill messages for alpha, want exactly 1 (duplicates collapse via the name-keyed map)",
			wrapperCount)
	}
}

func TestNewManager_AlwaysLoadedSkills_EmptyStringEntrySkipped(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})
	pinAlwaysLoadedSkills(t, "")

	// The skip warning fires during Manager construction, not Build.
	obs := captureWiringLogs(t)

	repo := newTestRepository()
	seedHistory(t, repo, "48", &models.Message{Role: "user", Text: "hello"})

	mgr := NewManager(repo, false, requeststate.ScopeSubagentLeaf)
	res, err := mgr.Build(t.Context(), 48)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if res.Status != ctxbuild.BuildStatusReady {
		t.Fatalf("Status = %s, want %s", res.Status, ctxbuild.BuildStatusReady)
	}
	for _, mc := range res.Messages {
		if strings.Contains(msgText(mc), "<loaded_skill name=") {
			t.Errorf("loaded_skill message present despite unresolvable empty-string name:\n%s", msgText(mc))
		}
	}
	warned := false
	for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
		if !strings.Contains(e.Message, "failed to load persisted skill for context injection, skipping") {
			continue
		}
		for _, f := range e.Context {
			if f.Key == "skillName" && f.String == "" {
				warned = true
			}
		}
	}
	if !warned {
		t.Errorf("the skip must be warned about with an empty skillName; warn entries: %v",
			obs.FilterLevelExact(zapcore.WarnLevel).All())
	}
}

func TestNewManager_MerkleFlagPropagation(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})

	repo := newTestRepository()
	seedHistory(t, repo, "45", &models.Message{Role: "user", Text: "history"})

	mgr := NewManager(repo, false, requeststate.ScopeSubagentLeaf)
	res, err := mgr.Build(t.Context(), 45)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if res.Status != ctxbuild.BuildStatusReady {
		t.Fatalf("Status = %s, want %s (merkle disabled must never pend compaction)",
			res.Status, ctxbuild.BuildStatusReady)
	}
	if res.PendingCompaction != nil {
		t.Error("PendingCompaction must be nil when merkle is disabled")
	}
}

// TestNewManagerCatalogFrozenAtConstruction pins the chosen snapshot
// timing: the deferred-tool catalogs are resolved once at Manager
// construction, so a mid-process finalization never changes what an
// already-built Manager emits; only a Manager constructed afterwards sees
// the new catalog.
func TestNewManagerCatalogFrozenAtConstruction(t *testing.T) {
	setupTestConfig(t)

	before := NewManager(nil, false, requeststate.ScopeSubagentLeaf)
	if hasCatalog(before.BuildMinimal("sys", "task")) {
		t.Error("a manager built before finalization never gains a catalog")
	}

	set := finalizeWiringSet(t)
	t.Cleanup(func() { toolsearch.SetActive(nil) })
	toolsearch.SetActive(set)

	if hasCatalog(before.BuildMinimal("sys", "task")) {
		t.Error("the already-built manager keeps its frozen catalog-free view")
	}

	after := NewManager(nil, false, requeststate.ScopeSubagentLeaf)
	contents := after.BuildMinimal("sys", "task")
	catalog := toolsearch.RenderCatalog(set, requeststate.ScopeSubagentLeaf)
	idx := -1
	for i, mc := range contents {
		if msgText(mc) == catalog {
			idx = i
		}
	}
	if idx < 1 || idx != len(contents)-2 {
		t.Errorf("a manager built after finalization must carry the catalog right before the task prompt, got index %d of %d", idx, len(contents))
	}
	if toolsearch.RenderCatalog(set, requeststate.ScopeMain) != catalog {
		t.Error("the guard set keeps leaf and main catalogs identical")
	}
}

// hasCatalog reports whether any message carries a rendered catalog block.
func hasCatalog(contents []llms.MessageContent) bool {
	for _, mc := range contents {
		if strings.Contains(msgText(mc), "<deferred_tools>") {
			return true
		}
	}
	return false
}

// finalizeWiringSet builds a one-member FINAL set for catalog wiring tests.
func finalizeWiringSet(t *testing.T) *toolsearch.DeferredSet {
	t.Helper()
	view := &wiringFixtureView{tools: []llms.Tool{{
		Type:     "function",
		Function: &llms.FunctionDefinition{Name: "mcp_wiring_one", Description: "wiring fixture"},
	}}}
	cfg := config.ToolSearchConfig{Enabled: true}
	set := toolsearch.Finalize(cfg, toolsearch.DeriveCandidates(view, cfg), toolsearch.ResolvedSummaries{}, nil)
	if set == nil {
		t.Fatal("finalization produced no set for the wiring fixture")
	}
	return set
}

// wiringFixtureView is the minimal registry view finalization consumes.
type wiringFixtureView struct{ tools []llms.Tool }

func (v *wiringFixtureView) ListTools() []string {
	names := make([]string, 0, len(v.tools))
	for _, schema := range v.tools {
		if schema.Function != nil {
			names = append(names, schema.Function.Name)
		}
	}
	slices.Sort(names)
	return names
}

func (v *wiringFixtureView) GetOpenAISchemas() []llms.Tool { return v.tools }

func (v *wiringFixtureView) GetToolView(name string) (toolsearch.ToolView, error) {
	for _, schema := range v.tools {
		if schema.Function != nil && schema.Function.Name == name {
			return wiringFixtureTool{tool: schema}, nil
		}
	}
	return nil, fmt.Errorf("wiring fixture registry has no tool %q", name)
}

type wiringFixtureTool struct{ tool llms.Tool }

func (t wiringFixtureTool) Description() string {
	if t.tool.Function == nil {
		return ""
	}
	return t.tool.Function.Description
}

func (t wiringFixtureTool) GetOpenAISchema() llms.Tool { return t.tool }

func (b *testContextBucket) ReadCompactionState(keys []string) ([]*models.Message, map[string][]byte, string, error) {
	b.mu.RLock()
	defer b.mu.RUnlock()
	values := make(map[string][]byte, len(keys))
	for _, key := range keys {
		values[key] = append([]byte(nil), b.data[key]...)
	}
	return append([]*models.Message(nil), b.messages[""]...), values, "fixture", nil
}

func (b *testContextBucket) CommitCompactionState(_ []*models.Message, _ map[string][]byte, _ string, _ []*models.Message, _ map[string][]byte) error {
	return fmt.Errorf("this context fixture supports read-only builds")
}
