package ctxwiring

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// captureWiringLogs swaps the global logging singleton's underlying zap
// logger for an observer-backed one; restored on cleanup.
func captureWiringLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, obs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return obs
}

// writePromptFile creates a prompt file in a temp dir and returns its path.
func writePromptFile(t *testing.T, content string) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "prompt.txt")
	require.NoError(t, os.WriteFile(path, []byte(content), 0o644))
	return path
}

// TestAssembleSystemPrompt_RulesInSortedOrder: the prompt content comes
// first, then rule files in sorted filename order regardless of creation
// order.
func TestAssembleSystemPrompt_RulesInSortedOrder(t *testing.T) {
	promptPath := writePromptFile(t, "PROMPT-CONTENT")

	rulesDir := t.TempDir()
	// Deliberately created out of order.
	for _, tc := range []struct{ name, body string }{
		{"c_rule.md", "RULE-C-CONTENT"},
		{"a_rule.md", "RULE-A-CONTENT"},
		{"b_rule.md", "RULE-B-CONTENT"},
	} {
		require.NoError(t, os.WriteFile(filepath.Join(rulesDir, tc.name), []byte(tc.body), 0o644))
	}

	got := AssembleSystemPrompt(promptPath, rulesDir)

	assert.True(t, strings.HasPrefix(got, "PROMPT-CONTENT"), "prompt content must come first")
	ia := strings.Index(got, "RULE-A-CONTENT")
	ib := strings.Index(got, "RULE-B-CONTENT")
	ic := strings.Index(got, "RULE-C-CONTENT")
	require.NotEqual(t, -1, ia)
	require.NotEqual(t, -1, ib)
	require.NotEqual(t, -1, ic)
	assert.Less(t, ia, ib, "rules must appear in sorted filename order (a before b)")
	assert.Less(t, ib, ic, "rules must appear in sorted filename order (b before c)")
	assert.Less(t, strings.Index(got, "PROMPT-CONTENT"), ia, "prompt precedes all rules")
}

// TestAssembleSystemPrompt_PromptFallback: a missing prompt file and an
// empty one both degrade to the built-in default identity with a warning.
func TestAssembleSystemPrompt_PromptFallback(t *testing.T) {
	for _, tc := range []struct {
		name       string
		promptPath string
	}{
		{name: "missing file", promptPath: filepath.Join(t.TempDir(), "does-not-exist.txt")},
		{name: "empty file", promptPath: writePromptFile(t, "   \n\t")},
	} {
		t.Run(tc.name, func(t *testing.T) {
			obs := captureWiringLogs(t)

			got := AssembleSystemPrompt(tc.promptPath, "")

			assert.Equal(t, DefaultOrchestratorPrompt, got,
				"unreadable or empty prompt must degrade to the built-in default")
			warned := false
			for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
				if strings.Contains(e.Message, "using the built-in default identity") {
					warned = true
				}
			}
			assert.True(t, warned, "the fallback must be warned about")
		})
	}
}

// TestAssembleSystemPrompt_MissingRulesDir: a missing rules directory is
// not an error; the result is the prompt alone.
func TestAssembleSystemPrompt_MissingRulesDir(t *testing.T) {
	promptPath := writePromptFile(t, "PROMPT-ONLY")

	got := AssembleSystemPrompt(promptPath, filepath.Join(t.TempDir(), "missing-rules"))

	assert.Equal(t, "PROMPT-ONLY", got)
}

// TestAssembleSystemPrompt_EmptyParameters: empty prompt path also selects
// the default identity (the caller may pass no configured path at all).
func TestAssembleSystemPrompt_EmptyParameters(t *testing.T) {
	got := AssembleSystemPrompt("", "")
	assert.Equal(t, DefaultOrchestratorPrompt, got)
}

// TestParameterizedManager_BuildMinimalIdentity: BuildMinimal carries the
// assembled orchestrator identity as its system prompt, and the skills
// reminder is identical to the main path's (shared skills directory).
func TestParameterizedManager_BuildMinimalIdentity(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{"alpha": "ALPHA-BODY"})

	promptPath := writePromptFile(t, "ORCHESTRATOR-IDENTITY")
	rulesDir := t.TempDir()
	require.NoError(t, os.WriteFile(filepath.Join(rulesDir, "z_rule.md"), []byte("RULE-Z"), 0o644))

	// A nil repo is acceptable: BuildMinimal never touches storage.
	mgr := NewParameterizedManager(nil, false, promptPath, rulesDir, requeststate.ScopeOrchestrator)

	assembled := AssembleSystemPrompt(promptPath, rulesDir)
	assert.Contains(t, assembled, "ORCHESTRATOR-IDENTITY")
	assert.Contains(t, assembled, "RULE-Z")

	out := mgr.BuildMinimal(assembled, "TASK-PROMPT")

	require.GreaterOrEqual(t, len(out), 2)
	assert.Equal(t, assembled, msgText(out[0]),
		"message 0 must be the assembled orchestrator identity verbatim")

	// The reminder equals the main path's rendering: same shared skills
	// directory and loader state.
	expectedReminder, err := skills.RenderSkillsReminder(
		skills.GetLoader().SkillsDir,
		skills.FormatSkillsMetadata(skills.GetLoader().GetMeta()),
	)
	require.NoError(t, err)
	assert.Equal(t, expectedReminder, msgText(out[1]))

	assert.Equal(t, "TASK-PROMPT", msgText(out[2]))
}

// TestParameterizedManager_SharedBlocksMatchMainPath: with identical Build
// inputs, the parameterized variant and NewManager render the same shared
// blocks (reminder), because the skills directory and loader are shared.
func TestParameterizedManager_SharedBlocksMatchMainPath(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{"alpha": "ALPHA-BODY"})

	mainMgr := NewManager(nil, false, requeststate.ScopeMain)
	parMgr := NewParameterizedManager(nil, false, "any-prompt-path", "any-rules-dir", requeststate.ScopeOrchestrator)

	a := mainMgr.BuildMinimal("X", "T")
	b := parMgr.BuildMinimal("X", "T")
	require.Len(t, a, 3)
	require.Len(t, b, 3)
	assert.Equal(t, msgText(a[1]), msgText(b[1]), "shared blocks must render identically")
}

// TestParameterizedManager_DefaultsMatchMainPathByteForByte: when the
// parameters equal the main path's values, the parameterized constructor's
// full Build output is byte-identical to NewManager's - the identity
// split must not change the default wiring.
func TestParameterizedManager_DefaultsMatchMainPathByteForByte(t *testing.T) {
	setupTestConfig(t)
	pinAlwaysLoadedSkills(t, "improved-thinking")
	seedSkills(t, map[string]string{"improved-thinking": "PERSISTED-CONTENT-MARKER"})

	repoMain := newTestRepository()
	seedHistory(t, repoMain, "77", &models.Message{Role: "user", Text: "PARITY-HISTORY-MARKER"})
	repoPar := newTestRepository()
	seedHistory(t, repoPar, "77", &models.Message{Role: "user", Text: "PARITY-HISTORY-MARKER"})

	mainMgr := NewManager(repoMain, false, requeststate.ScopeMain)
	parMgr := NewParameterizedManager(repoPar, false,
		config.GetConfig().MainSystemPromptFilePath, "./rules", requeststate.ScopeMain)

	a, err := mainMgr.Build(t.Context(), 77)
	require.NoError(t, err)
	b, err := parMgr.Build(t.Context(), 77)
	require.NoError(t, err)
	require.Equal(t, a.Status, b.Status)

	require.Len(t, a.Messages, len(b.Messages))
	for i := range a.Messages {
		assert.Equal(t, a.Messages[i].Role, b.Messages[i].Role, "msg %d role", i)
		assert.Equal(t, msgText(a.Messages[i]), msgText(b.Messages[i]), "msg %d text must be byte-identical", i)
	}
}
