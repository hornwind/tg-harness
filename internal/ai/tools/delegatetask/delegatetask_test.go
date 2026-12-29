package delegatetask

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	openai "github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	dto "github.com/prometheus/client_model/go"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// mockSchemaProvider implements toolSchemaProvider for testing
type mockSchemaProvider struct {
	tools      []llms.Tool
	callResult interface{}
	callError  error
	repo       models.Repository
}

func (m *mockSchemaProvider) GetRepository() models.Repository { return m.repo }

func (m *mockSchemaProvider) GetFilteredToolSchemas(excludeTools ...string) []llms.Tool {
	if m.tools == nil {
		return []llms.Tool{}
	}
	// Simple filter: exclude tools by name
	excludeMap := make(map[string]bool)
	for _, name := range excludeTools {
		excludeMap[name] = true
	}
	var result []llms.Tool
	for _, tool := range m.tools {
		if !excludeMap[tool.Function.Name] {
			result = append(result, tool)
		}
	}
	return result
}

func (m *mockSchemaProvider) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	return m.callResult, m.callError
}

func TestNewDelegateTaskTool(t *testing.T) {
	t.Run("creates tool with executor", func(t *testing.T) {
		mock := &mockSchemaProvider{}
		tool := NewDelegateTaskTool(mock)

		assert.NotNil(t, tool)
		assert.Equal(t, mock, tool.executor)
	})
}

func TestDelegateTaskTool_Name(t *testing.T) {
	tool := NewDelegateTaskTool(&mockSchemaProvider{})
	assert.Equal(t, "delegate_task", tool.Name())
}

func TestDelegateTaskTool_Description(t *testing.T) {
	tool := NewDelegateTaskTool(&mockSchemaProvider{})
	desc := tool.Description()

	assert.NotEmpty(t, desc)
	assert.Contains(t, desc, "sub-agent")
	assert.Contains(t, desc, "complex")
}

func TestDelegateTaskTool_GetOpenAISchema(t *testing.T) {
	tool := NewDelegateTaskTool(&mockSchemaProvider{})
	schema := tool.GetOpenAISchema()

	assert.Equal(t, "function", schema.Type)
	assert.NotNil(t, schema.Function)
	assert.Equal(t, "delegate_task", schema.Function.Name)
	assert.NotEmpty(t, schema.Function.Description)

	// Verify parameters structure
	params, ok := schema.Function.Parameters.(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, "object", params["type"])

	properties, ok := params["properties"].(map[string]interface{})
	require.True(t, ok)

	// Check required parameter: prompt
	_, hasPrompt := properties["prompt"]
	assert.True(t, hasPrompt, "schema should have 'prompt' property")

	// Check optional parameter: subagent_type
	_, hasSubagentType := properties["subagent_type"]
	assert.True(t, hasSubagentType, "schema should have 'subagent_type' property")

	// Check that tools and timeout are NOT in schema (moved to package-level vars)
	_, hasTools := properties["tools"]
	assert.False(t, hasTools, "schema should NOT have 'tools' property (moved to package vars)")

	_, hasTimeout := properties["timeout"]
	assert.False(t, hasTimeout, "schema should NOT have 'timeout' property (moved to package vars)")

	// Check required fields
	required, ok := params["required"].([]string)
	require.True(t, ok)
	assert.Contains(t, required, "prompt")
}

func TestDelegateTaskTool_ValidateParameters(t *testing.T) {
	tool := NewDelegateTaskTool(&mockSchemaProvider{})

	tests := []struct {
		name    string
		params  map[string]interface{}
		wantErr bool
		errMsg  string
	}{
		{
			name: "valid minimal params",
			params: map[string]interface{}{
				"prompt": "Do something",
			},
			wantErr: false,
		},
		{
			name: "valid with extra params (ignored)",
			params: map[string]interface{}{
				"prompt":  "Do something",
				"tools":   []interface{}{"tool1", "tool2"},
				"timeout": "5m",
			},
			wantErr: false,
		},
		{
			name:    "missing prompt",
			params:  map[string]interface{}{},
			wantErr: true,
			errMsg:  "prompt is required",
		},
		{
			name: "empty prompt",
			params: map[string]interface{}{
				"prompt": "",
			},
			wantErr: true,
			errMsg:  "prompt is required",
		},
		{
			name: "prompt not string",
			params: map[string]interface{}{
				"prompt": 123,
			},
			wantErr: true,
			errMsg:  "prompt is required",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tool.ValidateParameters(tt.params)

			if tt.wantErr {
				assert.Error(t, err)
				if tt.errMsg != "" {
					assert.Contains(t, err.Error(), tt.errMsg)
				}
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestDelegateTaskTool_HasRequestScopedState(t *testing.T) {
	tool := NewDelegateTaskTool(&mockSchemaProvider{})
	assert.False(t, tool.HasRequestScopedState())
}

func TestDelegateTaskTool_Call_InvalidJSON(t *testing.T) {
	tool := NewDelegateTaskTool(&mockSchemaProvider{})

	result, err := tool.Call(context.Background(), "not valid json")

	assert.Error(t, err)
	assert.Contains(t, err.Error(), "invalid JSON input")
	assert.Empty(t, result)
}

func TestDelegateTaskTool_Call_MissingPrompt(t *testing.T) {
	tool := NewDelegateTaskTool(&mockSchemaProvider{})

	result, err := tool.Call(context.Background(), `{"tools": ["tool1"]}`)

	assert.Error(t, err)
	assert.Contains(t, err.Error(), "prompt is required")
	assert.Empty(t, result)
}

func TestDelegateTaskTool_GetFilteredToolSchemas(t *testing.T) {
	t.Run("filters excluded tools", func(t *testing.T) {
		mock := &mockSchemaProvider{
			tools: []llms.Tool{
				{Type: "function", Function: &llms.FunctionDefinition{Name: "Task"}},
				{Type: "function", Function: &llms.FunctionDefinition{Name: "aletheia"}},
				{Type: "function", Function: &llms.FunctionDefinition{Name: "other_tool"}},
			},
		}

		filtered := mock.GetFilteredToolSchemas("Task", "aletheia")

		assert.Len(t, filtered, 1)
		assert.Equal(t, "other_tool", filtered[0].Function.Name)
	})

	t.Run("returns all when no exclusions", func(t *testing.T) {
		mock := &mockSchemaProvider{
			tools: []llms.Tool{
				{Type: "function", Function: &llms.FunctionDefinition{Name: "tool1"}},
				{Type: "function", Function: &llms.FunctionDefinition{Name: "tool2"}},
			},
		}

		filtered := mock.GetFilteredToolSchemas()

		assert.Len(t, filtered, 2)
	})
}

func TestDelegateTaskInput_Structure(t *testing.T) {
	input := DelegateTaskInput{
		Prompt:       "Test prompt",
		SubagentType: "agent-critic",
	}

	assert.Equal(t, "Test prompt", input.Prompt)
	assert.Equal(t, "agent-critic", input.SubagentType)
}

func TestPackageDefaults(t *testing.T) {
	// Verify package-level defaults are reasonable
	assert.Equal(t, 70*time.Minute, fallbackTimeout)
	assert.Equal(t, 180, maxIterations)
	assert.Contains(t, lightweight.SubagentExcludedTools, "delegate_task")
	assert.Contains(t, lightweight.SubagentExcludedTools, "aletheia_solve")
	assert.Contains(t, lightweight.SubagentExcludedTools, "agent")
	assert.Contains(t, lightweight.SubagentExcludedTools, "orchestrator_status")
	assert.Contains(t, lightweight.SubagentExcludedTools, "orchestrator_stop")
	assert.Contains(t, lightweight.SubagentExcludedTools, "attach_files")
	assert.Contains(t, NewDelegateTaskTool(&mockSchemaProvider{}).Description(), "attach_files")
	assert.NotEmpty(t, defaultSystemPrompt)
}

// Test interface compliance
func TestDelegateTaskTool_InterfaceCompliance(t *testing.T) {
	// This test ensures delegateTaskTool implements the expected interfaces
	// The compile-time check at the top of delegatetask.go handles this,
	// but we add this test for documentation purposes.

	// Call resolves the request context through ctxwiring.NewManager before
	// anything else can fail, and that constructor reads the global config;
	// without an installed config it panics on the nil pointer.
	setupForkConfig(t)

	tool := NewDelegateTaskTool(&mockSchemaProvider{})

	// Verify langchainToolCore interface methods exist and work
	_ = tool.Name()
	_ = tool.Description()
	_, _ = tool.Call(context.Background(), `{"prompt": "test"}`)

	// Verify GetOpenAISchema
	schema := tool.GetOpenAISchema()
	assert.NotNil(t, schema.Function)
}

// Test error handling with mock executor
func TestDelegateTaskTool_Call_WithMockExecutor(t *testing.T) {
	t.Run("handles tool schema provider", func(t *testing.T) {
		mock := &mockSchemaProvider{
			tools: []llms.Tool{
				{Type: "function", Function: &llms.FunctionDefinition{Name: "test_tool"}},
			},
		}

		_ = NewDelegateTaskTool(mock) // Verify construction works

		// Just verify the tool can be created and schema filtering works
		filtered := mock.GetFilteredToolSchemas("Task", "aletheia", "image_generation")
		assert.Len(t, filtered, 1)
		assert.Equal(t, "test_tool", filtered[0].Function.Name)
	})
}

// ---------------------------------------------------------------------------
// fork_context tests
// ---------------------------------------------------------------------------

// mockRepo implements models.Repository for testing.
type mockRepo struct {
	bucket    models.ContextBucket
	getBktErr error
}

func (m *mockRepo) CreateBucket(string) error      { return nil }
func (m *mockRepo) DeleteBucket(string) error      { return nil }
func (m *mockRepo) InitContextBucket(string) error { return nil }
func (m *mockRepo) GetRunBucket(string) (models.RunBucket, error) {
	return nil, nil //nolint:nilnil // unused stub: the real repo errors instead of returning nil
}
func (m *mockRepo) GetBuckets() ([]string, error)   { return nil, nil }
func (m *mockRepo) GetTgBuckets() ([]string, error) { return nil, nil }
func (m *mockRepo) Close()                          {}

func (m *mockRepo) GetCtxBucket(string) (models.ContextBucket, error) {
	if m.getBktErr != nil {
		return nil, m.getBktErr
	}
	return m.bucket, nil
}

// contextWithChatID creates a context.Context with a valid requestID
// from which GetChatIDFromContext can extract the given chatID.
func contextWithChatID(chatID int64) context.Context {
	requestID := requeststate.GenerateRequestID(chatID)
	return requeststate.SetRequestIDInContext(context.Background(), requestID)
}

func TestDelegateTaskTool_GetOpenAISchema_ForkContext(t *testing.T) {
	tool := NewDelegateTaskTool(&mockSchemaProvider{})
	schema := tool.GetOpenAISchema()

	params, ok := schema.Function.Parameters.(map[string]interface{})
	require.True(t, ok)

	properties, ok := params["properties"].(map[string]interface{})
	require.True(t, ok)

	forkContext, hasForkContext := properties["fork_context"]
	assert.True(t, hasForkContext, "schema should have 'fork_context' property")

	fcProps, ok := forkContext.(map[string]interface{})
	require.True(t, ok)
	assert.Equal(t, "boolean", fcProps["type"])

	required, ok := params["required"].([]string)
	require.True(t, ok)
	for _, r := range required {
		assert.NotEqual(t, "fork_context", r)
	}
}

func TestDelegateTaskTool_Description_ForkContext(t *testing.T) {
	tool := NewDelegateTaskTool(&mockSchemaProvider{})
	desc := tool.Description()
	assert.Contains(t, desc, "fork_context")
	assert.Contains(t, desc, "By default")
}

func TestDelegateTaskInput_ForkContext(t *testing.T) {
	t.Run("default is false", func(t *testing.T) {
		input := DelegateTaskInput{Prompt: "test"}
		assert.False(t, input.ForkContext)
	})

	t.Run("JSON unmarshal", func(t *testing.T) {
		jsonStr := `{"prompt": "test", "fork_context": true}`
		var input DelegateTaskInput
		err := json.Unmarshal([]byte(jsonStr), &input)
		require.NoError(t, err)
		assert.True(t, input.ForkContext)
	})
}

// ---------------------------------------------------------------------------
// Fork-path regression tests for buildForkContext + appendSubagentSuffix
// ---------------------------------------------------------------------------

// forkBucket is a working ContextBucket that records every content-mutating
// call so the no-writes test can assert the fork Build performs none. The fork
// Build runs single-threaded, so (unlike the ctxwiring test bucket) no locking.
type forkBucket struct {
	messages    []*models.Message
	data        map[string][]byte
	storeCalls  int
	setCalls    int
	switchCalls int
	shrinkCalls int
}

func newForkBucket() *forkBucket {
	return &forkBucket{data: map[string][]byte{}}
}

func (b *forkBucket) CreateNestedBucket(string) error { return nil }

func (b *forkBucket) StoreMessages(_ string, msgs []models.Message) error {
	b.storeCalls++
	for i := range msgs {
		c := msgs[i]
		b.messages = append(b.messages, &c)
	}
	return nil
}

func (b *forkBucket) StoreAndSwitchContext(_ string, msgs []*models.Message) error {
	b.switchCalls++
	b.messages = append([]*models.Message(nil), msgs...)
	return nil
}

func (b *forkBucket) GetLastMessage(string) (*models.Message, error) {
	if len(b.messages) == 0 {
		return nil, fmt.Errorf("no messages")
	}
	return b.messages[len(b.messages)-1], nil
}

func (b *forkBucket) ShrinkTo(string, int) error {
	b.shrinkCalls++
	return nil
}

func (b *forkBucket) Set(key string, value []byte) error {
	b.setCalls++
	b.data[key] = value
	return nil
}

func (b *forkBucket) Get(key string) ([]byte, error) {
	if v, ok := b.data[key]; ok {
		return v, nil
	}
	return nil, fmt.Errorf("key not found: %s", key)
}

func (b *forkBucket) GetCurrentContext(string) ([]*models.Message, error) {
	out := make([]*models.Message, len(b.messages))
	copy(out, b.messages)
	return out, nil
}

var _ models.ContextBucket = (*forkBucket)(nil)

// setupForkConfig installs a minimal global config with a real system prompt
// file so ctxbuild.Build does not fail with ErrEmptySystemPrompt. Restored on
// cleanup.
func setupForkConfig(t *testing.T) {
	t.Helper()
	promptFile := filepath.Join(t.TempDir(), "prompt.txt")
	if err := os.WriteFile(promptFile, []byte("FORK-TEST-SYSTEM-PROMPT"), 0644); err != nil {
		t.Fatalf("write prompt file: %v", err)
	}
	prev := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: promptFile,
		CharacterName:            "test-bot",
	})
	t.Cleanup(func() { config.SetConfig(prev) })
}

// seedForkSkills points the singleton skills loader at a temp dir holding one
// skill per map entry (name -> body marker) and rescans. Restored on cleanup.
func seedForkSkills(t *testing.T, bodies map[string]string) {
	t.Helper()
	dir := t.TempDir()
	for name, body := range bodies {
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

// captureLogs swaps the global logging singleton's underlying zap logger for an
// observer-backed one and returns the observer; the original is restored on
// cleanup. buildForkContext obtains its logger via logging.GetLogger(), so
// reassigning the embedded SugaredLogger field reroutes every caller (including
// the component-tagged derived loggers).
func captureLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, obs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return obs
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

// warnField reports whether the observed logs carry a warn-level entry with the
// given field key/value pair.
func warnField(obs *observer.ObservedLogs, key, value string) bool {
	for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
		for _, f := range e.Context {
			if f.Key == key && f.String == value {
				return true
			}
		}
	}
	return false
}

// TestForkContext_PrefixIdentity: the fork prefix is byte-identical to
// the main (msghandler) path Build output for the same chat/bucket state.
func TestForkContext_PrefixIdentity(t *testing.T) {
	setupForkConfig(t)
	// Different package from ctxwiring: pin the seeded fixture inline so
	// both sides inject it and the byte comparison covers that step.
	config.GetConfig().AlwaysLoadedSkills = []string{"improved-thinking"}
	seedForkSkills(t, map[string]string{"improved-thinking": "PERSISTED-MARKER"})

	bkt := newForkBucket()
	bkt.messages = []*models.Message{{Role: "user", Text: "hello from main chat"}}
	repo := &mockRepo{bucket: bkt}

	const chatID int64 = 4242
	ctx := contextWithChatID(chatID)

	// Main path: merkle compaction ON, exactly as msghandler wires it.
	mainMgr := ctxwiring.NewManager(repo, true, requeststate.ScopeMain)
	mainRes, err := mainMgr.Build(ctx, chatID)
	require.NoError(t, err)
	require.Equal(t, ctxbuild.BuildStatusReady, mainRes.Status, "precondition: main path must be ready")

	// Fork path: merkle OFF (read-only, always ready) via buildForkContext.
	// Unknown agent + no skills => suffix is a single human message.
	tool := NewDelegateTaskTool(&mockSchemaProvider{repo: repo})
	forkMgr := ctxwiring.NewManager(repo, false, requeststate.ScopeSubagentLeaf)
	_, full, _, forkErr := tool.buildForkContext(ctx, forkMgr, "", nil, "FORK-TASK-PROMPT")
	if forkErr != nil {
		t.Fatalf("fork context: %v", forkErr)
	}
	require.NotEmpty(t, full)

	prefix := full[:len(full)-1] // drop the trailing human message
	require.Len(t, mainRes.Messages, len(prefix),
		"fork prefix length must equal main Build output length")
	for i := range mainRes.Messages {
		assert.Equal(t, mainRes.Messages[i].Role, prefix[i].Role, "msg %d role", i)
		assert.Equal(t, msgText(mainRes.Messages[i]), msgText(prefix[i]), "msg %d text", i)
	}

	last := full[len(full)-1]
	assert.Equal(t, llms.ChatMessageTypeHuman, last.Role)
	assert.Equal(t, "FORK-TASK-PROMPT", msgText(last))
}

// TestForkContext_LayoutSegmentsAndProtectedTaskBoundary: the production fork
// construction captures the ordered segment layout and keeps the agent, skill
// and task suffix as the protected task boundary.
func TestForkContext_LayoutSegmentsAndProtectedTaskBoundary(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{"alpha": "ALPHA-BODY", "beta": "BETA-BODY"})

	bkt := newForkBucket()
	require.NoError(t, bkt.Set(ctxbuild.KeyPinnedMemory, []byte("PINNED-MARKER")))
	require.NoError(t, bkt.Set(ctxbuild.KeyCompactedContext, []byte("PRIOR-SUMMARY-MARKER")))
	require.NoError(t, bkt.StoreAndSwitchContext("", []*models.Message{
		{Role: "user", Text: "INHERITED-ONE"},
		{Role: "assistant", Text: "INHERITED-TWO"},
	}))
	repo := &mockRepo{bucket: bkt}
	tool := NewDelegateTaskTool(&mockSchemaProvider{repo: repo})
	forkMgr := ctxwiring.NewManager(repo, false, requeststate.ScopeSubagentLeaf)

	mode, history, layout, err := tool.buildForkContext(
		contextWithChatID(4243), forkMgr, "AGENT-SYSTEM", []string{"alpha", "beta"}, "FORK-TASK",
	)
	require.NoError(t, err)
	assert.Equal(t, constructionFork, mode)

	wantKinds := []sessioncompact.SegmentKind{
		sessioncompact.SegmentProtectedStatic,
		sessioncompact.SegmentProtectedPinnedMemory,
		sessioncompact.SegmentEligiblePriorSummary,
		sessioncompact.SegmentProtectedExamples,
		sessioncompact.SegmentEligibleInherited,
		sessioncompact.SegmentProtectedTask,
		sessioncompact.SegmentEligibleWorking,
	}
	require.Len(t, layout.Segments, len(wantKinds))
	for i, kind := range wantKinds {
		assert.Equal(t, kind, layout.Segments[i].Kind, "segment %d kind", i)
	}
	staticCount := layout.Segments[0].Count
	require.Greater(t, staticCount, 0)
	assert.Equal(t, 1, layout.Segments[1].Count)
	assert.Equal(t, 1, layout.Segments[2].Count)
	assert.Equal(t, 0, layout.Segments[3].Count)
	assert.Equal(t, 2, layout.Segments[4].Count)
	assert.Equal(t, 4, layout.Segments[5].Count)
	assert.Equal(t, 0, layout.Segments[6].Count)

	taskStart := staticCount + 1 + 1 + 0 + 2
	assert.Equal(t, len(history)-4, taskStart, "protected task boundary precedes exactly the suffix")
	assert.Contains(t, msgText(history[staticCount]), "<pinned_memory>")
	assert.Contains(t, msgText(history[staticCount+1]), "<context_summary>")
	assert.Equal(t, "INHERITED-ONE", msgText(history[staticCount+2]))
	assert.Equal(t, "INHERITED-TWO", msgText(history[staticCount+3]))
	assert.Equal(t, llms.ChatMessageTypeSystem, history[taskStart].Role)
	assert.Equal(t, "AGENT-SYSTEM", msgText(history[taskStart]))
	assert.Contains(t, msgText(history[taskStart+1]), "<loaded_skill name=\"alpha\">")
	assert.Contains(t, msgText(history[taskStart+2]), "<loaded_skill name=\"beta\">")
	assert.Equal(t, llms.ChatMessageTypeHuman, history[taskStart+3].Role)
	assert.Equal(t, "FORK-TASK", msgText(history[taskStart+3]))
	assert.Equal(t, len(history), taskStart+layout.Segments[5].Count)
}

// TestIsolatedContext_LayoutProtectsFullMinimalPrefix: the production isolated
// construction captures a minimal layout that protects the complete prefix,
// including the task message, and leaves working history open-ended.
func TestIsolatedContext_LayoutProtectsFullMinimalPrefix(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{"alpha": "ALPHA-BODY"})
	mgr := ctxwiring.NewManager(nil, false, requeststate.ScopeSubagentLeaf)

	history, layout := buildIsolatedContextWithLayout(mgr, "AGENT-PROMPT", []string{"alpha"}, "ISOLATED-TASK")
	require.Len(t, layout.Segments, 2)
	assert.Equal(t, sessioncompact.SegmentProtectedStatic, layout.Segments[0].Kind)
	assert.Equal(t, len(history), layout.Segments[0].Count)
	assert.Equal(t, sessioncompact.SegmentEligibleWorking, layout.Segments[1].Kind)
	assert.Equal(t, 0, layout.Segments[1].Count)

	require.NotEmpty(t, history)
	assert.Contains(t, msgText(history[0]), "AGENT-PROMPT")
	assert.Contains(t, msgText(history[0]), "<loaded_skill name=\"alpha\">")
	last := history[len(history)-1]
	assert.Equal(t, llms.ChatMessageTypeHuman, last.Role)
	assert.Equal(t, "ISOLATED-TASK", msgText(last))
}

// TestForkContext_NoBucketWrites: the fork Build (merkle off)
// performs zero content-mutation writes; status is always ready.
func TestForkContext_NoBucketWrites(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{})

	bkt := newForkBucket()
	bkt.messages = []*models.Message{{Role: "user", Text: "seeded history"}}
	repo := &mockRepo{bucket: bkt}

	tool := NewDelegateTaskTool(&mockSchemaProvider{repo: repo})
	forkMgr := ctxwiring.NewManager(repo, false, requeststate.ScopeSubagentLeaf)

	_, hist, _, forkErr := tool.buildForkContext(contextWithChatID(5050), forkMgr, "", nil, "prompt")
	if forkErr != nil {
		t.Fatalf("fork context: %v", forkErr)
	}
	require.NotEmpty(t, hist)

	assert.Equal(t, 0, bkt.setCalls, "fork Build must not call Set")
	assert.Equal(t, 0, bkt.storeCalls, "fork Build must not call StoreMessages")
	assert.Equal(t, 0, bkt.switchCalls, "fork Build must not call StoreAndSwitchContext")
	assert.Equal(t, 0, bkt.shrinkCalls, "fork Build must not call ShrinkTo")
}

// TestForkContext_SuffixOrder: suffix is exactly
// [prefix...][agent sys][skill1 sys][skill2 sys][human]; the human message
// carries the prompt verbatim.
func TestForkContext_SuffixOrder(t *testing.T) {
	seedForkSkills(t, map[string]string{"alpha": "ALPHA-BODY", "beta": "BETA-BODY"})

	prefix := []llms.MessageContent{{
		Role:  llms.ChatMessageTypeSystem,
		Parts: []llms.ContentPart{llms.TextContent{Text: "PREFIX-MARKER"}},
	}}

	out := appendSubagentSuffix(prefix, "AGENT-CONTENT", []string{"alpha", "beta"}, "verbatim task prompt")
	require.Len(t, out, 5) // prefix + agent + alpha + beta + human

	assert.Equal(t, llms.ChatMessageTypeSystem, out[0].Role)
	assert.Equal(t, "PREFIX-MARKER", msgText(out[0]))

	assert.Equal(t, llms.ChatMessageTypeSystem, out[1].Role)
	assert.Equal(t, "AGENT-CONTENT", msgText(out[1]))

	assert.Equal(t, llms.ChatMessageTypeSystem, out[2].Role)
	assert.Contains(t, msgText(out[2]), "<loaded_skill name=\"alpha\">")
	assert.Contains(t, msgText(out[2]), "ALPHA-BODY")

	assert.Equal(t, llms.ChatMessageTypeSystem, out[3].Role)
	assert.Contains(t, msgText(out[3]), "<loaded_skill name=\"beta\">")
	assert.Contains(t, msgText(out[3]), "BETA-BODY")

	assert.Equal(t, llms.ChatMessageTypeHuman, out[4].Role)
	assert.Equal(t, "verbatim task prompt", msgText(out[4]))
}

// TestForkContext_BuildErrorFallback: a forced Build error falls back to
// the isolated construction without failing, and BOTH records are captured --
// the warn (operation + cause + continuation) and the info record announcing
// the subagent run on the fallback context.
func TestForkContext_BuildErrorFallback(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{})

	repo := &mockRepo{
		bucket:    newForkBucket(),
		getBktErr: fmt.Errorf("bucket unreadable: disk on fire"),
	}

	tool := NewDelegateTaskTool(&mockSchemaProvider{repo: repo})
	forkMgr := ctxwiring.NewManager(repo, false, requeststate.ScopeSubagentLeaf)

	obs := captureLogs(t)
	_, hist, _, forkErr := tool.buildForkContext(contextWithChatID(6060), forkMgr, "AGENT-CONTENT", nil, "prompt")
	if forkErr != nil {
		t.Fatalf("fork context: %v", forkErr)
	}
	require.NotEmpty(t, hist)

	// Fallback shape (isolated construction via buildIsolatedContext): leading system, trailing human.
	require.GreaterOrEqual(t, len(hist), 2)
	assert.Equal(t, llms.ChatMessageTypeSystem, hist[0].Role)
	assert.Equal(t, llms.ChatMessageTypeHuman, hist[len(hist)-1].Role)

	var warnMsg string
	for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
		if strings.Contains(e.Message, "failed to build forked context") {
			warnMsg = e.Message
			break
		}
	}
	require.NotEmpty(t, warnMsg, "expected a warn about the failed fork build")
	assert.Contains(t, warnMsg, "failed to build forked context", "warn must name the operation")
	assert.Contains(t, warnMsg, "bucket missing or unreadable", "warn must give a plain-language cause")
	assert.Contains(t, warnMsg, "isolated minimal context", "warn must state the continuation")

	foundInfo := false
	for _, e := range obs.All() {
		if strings.Contains(e.Message, "fallback context") {
			foundInfo = true
			break
		}
	}
	assert.True(t, foundInfo, "expected an info-level log about the fallback context")
}

// TestForkContext_MissingChatIDFallback: no chat ID in request state ->
// isolated fallback with a warn log, flow does not fail.
func TestForkContext_MissingChatIDFallback(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{})

	repo := &mockRepo{bucket: newForkBucket()}
	tool := NewDelegateTaskTool(&mockSchemaProvider{repo: repo})
	forkMgr := ctxwiring.NewManager(repo, false, requeststate.ScopeSubagentLeaf)

	obs := captureLogs(t)
	// context.Background() carries no request ID -> GetChatIDFromContext false.
	_, hist, _, forkErr := tool.buildForkContext(context.Background(), forkMgr, "", nil, "prompt")
	if forkErr != nil {
		t.Fatalf("fork context: %v", forkErr)
	}
	require.NotEmpty(t, hist)
	require.GreaterOrEqual(t, len(hist), 2)
	assert.Equal(t, llms.ChatMessageTypeSystem, hist[0].Role)
	assert.Equal(t, llms.ChatMessageTypeHuman, hist[len(hist)-1].Role)

	foundWarn := false
	for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
		if strings.Contains(e.Message, "no chat ID in request state") {
			foundWarn = true
			break
		}
	}
	assert.True(t, foundWarn, "expected a warn about the missing chat ID")

	foundInfo := false
	for _, e := range obs.All() {
		if strings.Contains(e.Message, "fallback context") {
			foundInfo = true
			break
		}
	}
	assert.True(t, foundInfo, "expected an info-level log about the fallback context")
}

// TestForkContext_UnknownAgentNoSuffixMessage: an unknown agent resolves
// to empty agentContent, so no agent system message is appended and the prefix
// system prompt governs the run.
func TestForkContext_UnknownAgentNoSuffixMessage(t *testing.T) {
	prefix := []llms.MessageContent{{
		Role:  llms.ChatMessageTypeSystem,
		Parts: []llms.ContentPart{llms.TextContent{Text: "PREFIX-GOVERNS-RUN"}},
	}}

	// Empty agentContent (unknown-agent result) + no skills => prefix + human.
	out := appendSubagentSuffix(prefix, "", nil, "prompt")
	require.Len(t, out, 2)
	assert.Equal(t, "PREFIX-GOVERNS-RUN", msgText(out[0]))
	assert.Equal(t, llms.ChatMessageTypeHuman, out[1].Role)

	// Contrast: a resolved agent appends an agent system message.
	withAgent := appendSubagentSuffix(prefix, "AGENT-CONTENT", nil, "prompt")
	require.Len(t, withAgent, 3) // prefix + agent + human
	assert.Equal(t, llms.ChatMessageTypeSystem, withAgent[1].Role)
	assert.Equal(t, "AGENT-CONTENT", msgText(withAgent[1]))
}

// TestForkContext_SkillLoadFailureSkips: a frontmatter skill that fails
// to load is skipped with a warn naming the skill; the run continues and any
// loadable skill is still appended.
func TestForkContext_SkillLoadFailureSkips(t *testing.T) {
	seedForkSkills(t, map[string]string{"present-skill": "PRESENT-BODY"})

	prefix := []llms.MessageContent{{
		Role:  llms.ChatMessageTypeSystem,
		Parts: []llms.ContentPart{llms.TextContent{Text: "PREFIX"}},
	}}

	obs := captureLogs(t)
	out := appendSubagentSuffix(prefix, "", []string{"missing-skill", "present-skill"}, "prompt")
	require.Len(t, out, 3) // prefix + present-skill + human (missing-skill skipped)

	assert.Contains(t, msgText(out[1]), "<loaded_skill name=\"present-skill\">")
	assert.Contains(t, msgText(out[1]), "PRESENT-BODY")
	assert.Equal(t, llms.ChatMessageTypeHuman, out[2].Role)

	for _, mc := range out {
		assert.NotContains(t, msgText(mc), "<loaded_skill name=\"missing-skill\">")
	}
	assert.True(t, warnField(obs, "skill", "missing-skill"),
		"expected a warn carrying skill=missing-skill")
}

// Stored malformed argument strings survive replay verbatim.

func TestForkContext_PreservesMalformedToolCallArgs(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{})

	// Stored exactly as ctxbuild stores it: a JSON array of ContentPart.
	malformed := llms.ToolCall{
		ID:   "call_malformed",
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      "some_tool",
			Arguments: "this is not json",
		},
	}
	asstParts, err := json.Marshal([]llms.ContentPart{malformed})
	require.NoError(t, err)

	resp := llms.ToolCallResponse{ToolCallID: "call_malformed", Content: "tool result"}
	respParts, err := json.Marshal([]llms.ContentPart{resp})
	require.NoError(t, err)

	bkt := newForkBucket()
	bkt.messages = []*models.Message{
		{Role: "user", Text: "please use the tool"},
		{Role: "assistant", Text: "calling tool", ToolCalls: asstParts, ReasoningContent: "thinking"},
		{Role: "tool", ToolCalls: respParts},
	}
	repo := &mockRepo{bucket: bkt}

	tool := NewDelegateTaskTool(&mockSchemaProvider{repo: repo})
	forkMgr := ctxwiring.NewManager(repo, false, requeststate.ScopeSubagentLeaf)

	_, hist, _, forkErr := tool.buildForkContext(contextWithChatID(7070), forkMgr, "", nil, "prompt")
	if forkErr != nil {
		t.Fatalf("fork context: %v", forkErr)
	}
	require.NotEmpty(t, hist)

	var sanitized *llms.ToolCall
	for i := range hist {
		if hist[i].Role != llms.ChatMessageTypeAI {
			continue
		}
		for _, part := range hist[i].Parts {
			if tc, ok := part.(llms.ToolCall); ok {
				tcopy := tc
				sanitized = &tcopy
			}
		}
	}
	require.NotNil(t, sanitized, "expected an assistant tool call in the built history")
	require.NotNil(t, sanitized.FunctionCall)
	assert.Equal(t, "this is not json", sanitized.FunctionCall.Arguments,
		"stored arguments must survive replay verbatim")
	assert.Equal(t, "some_tool", sanitized.FunctionCall.Name, "function name must be preserved")
}

// ---------------------------------------------------------------------------
// Isolated-path regression tests (buildIsolatedContext via BuildMinimal)
// ---------------------------------------------------------------------------
//
// buildIsolatedContext performs no repository access, so every test constructs
// the Manager with a nil repo: if any code path touched the repo this would
// panic, which is the point. Manager construction itself is the only place a
// repo would ever be needed, and ctxwiring.NewManager never dereferences it.

// TestIsolatedContext_ExactThreeMessageShape: with the skills reminder
// non-empty, the context is exactly [system: prompt + folded skill envelopes]
// [system: skills reminder] [human: verbatim prompt]. The skills-location
// sentence is in message 2 only.
func TestIsolatedContext_ExactThreeMessageShape(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{"alpha": "ALPHA-BODY", "beta": "BETA-BODY"})

	mgr := ctxwiring.NewManager(nil, false, requeststate.ScopeSubagentLeaf)
	out := buildIsolatedContext(mgr, "AGENT-SYSTEM-PROMPT", []string{"alpha", "beta"}, "ISOLATED-TASK")

	require.Len(t, out, 3, "isolated context must be exactly 3 messages when reminder is non-empty")
	assert.Equal(t, llms.ChatMessageTypeSystem, out[0].Role)
	assert.Equal(t, llms.ChatMessageTypeSystem, out[1].Role)
	assert.Equal(t, llms.ChatMessageTypeHuman, out[2].Role)

	// Message 1: agent prompt followed by both folded skill envelopes. The
	// skills-location sentence must NOT be folded in here.
	msg0 := msgText(out[0])
	assert.Contains(t, msg0, "AGENT-SYSTEM-PROMPT")
	assert.Contains(t, msg0, "<loaded_skill name=\"alpha\">")
	assert.Contains(t, msg0, "ALPHA-BODY")
	assert.Contains(t, msg0, "<loaded_skill name=\"beta\">")
	assert.Contains(t, msg0, "BETA-BODY")
	assert.NotContains(t, msg0, "Skills are located at")

	// Message 2: exactly the wired skills reminder (same loader state).
	expectedReminder, err := skills.RenderSkillsReminder(
		skills.GetLoader().SkillsDir,
		skills.FormatSkillsMetadata(skills.GetLoader().GetMeta()),
	)
	require.NoError(t, err)
	assert.Equal(t, expectedReminder, msgText(out[1]))

	// Message 3: the prompt, verbatim.
	assert.Equal(t, "ISOLATED-TASK", msgText(out[2]))
}

// TestIsolatedContext_SkillsLocationSentenceAppearsOnce: the skills-location
// sentence appears exactly once across the whole context, in message 1 (the
// reminder), never folded into message 0.
func TestIsolatedContext_SkillsLocationSentenceAppearsOnce(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{"alpha": "ALPHA-BODY", "beta": "BETA-BODY"})

	mgr := ctxwiring.NewManager(nil, false, requeststate.ScopeSubagentLeaf)
	out := buildIsolatedContext(mgr, "AGENT-PROMPT", []string{"alpha", "beta"}, "task")

	const marker = "Skills are located at"
	count := 0
	idx := -1
	for i, mc := range out {
		c := strings.Count(msgText(mc), marker)
		count += c
		if c > 0 {
			idx = i
		}
	}
	assert.Equal(t, 1, count, "skills-location sentence must appear exactly once")
	assert.Equal(t, 1, idx, "skills-location sentence must live in the reminder message (index 1)")
}

// TestIsolatedContext_SkillLoadFailureSkips: a frontmatter skill that fails to
// load is skipped with a warn naming the skill; the run continues, the 3-message
// shape holds, and only the loadable skill is folded in.
func TestIsolatedContext_SkillLoadFailureSkips(t *testing.T) {
	setupForkConfig(t)
	// "present-skill" exists on disk; "missing-skill" does not.
	seedForkSkills(t, map[string]string{"present-skill": "PRESENT-BODY"})

	mgr := ctxwiring.NewManager(nil, false, requeststate.ScopeSubagentLeaf)
	obs := captureLogs(t)
	out := buildIsolatedContext(mgr, "AGENT-PROMPT", []string{"missing-skill", "present-skill"}, "task")

	require.Len(t, out, 3)
	msg0 := msgText(out[0])
	assert.Contains(t, msg0, "<loaded_skill name=\"present-skill\">")
	assert.Contains(t, msg0, "PRESENT-BODY")
	assert.NotContains(t, msg0, "<loaded_skill name=\"missing-skill\">")
	assert.True(t, warnField(obs, "skill", "missing-skill"),
		"expected a warn carrying skill=missing-skill")
}

// TestIsolatedContext_UnknownAgentDefaultPrompt: an unknown agent resolves to
// the default system prompt, which Call passes through as the isolated system
// prompt; message 0 starts with it.
func TestIsolatedContext_UnknownAgentDefaultPrompt(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{"alpha": "ALPHA-BODY"})

	mgr := ctxwiring.NewManager(nil, false, requeststate.ScopeSubagentLeaf)
	// Mirrors Call's wiring for an unknown agent: systemPromptToUse = default.
	out := buildIsolatedContext(mgr, defaultSystemPrompt, []string{"alpha"}, "task")

	require.Len(t, out, 3)
	assert.True(t, strings.HasPrefix(msgText(out[0]), defaultSystemPrompt),
		"message 0 must start with the default system prompt for an unknown agent")
}

// Benchmarks
func BenchmarkDelegateTaskTool_ValidateParameters(b *testing.B) {
	tool := NewDelegateTaskTool(&mockSchemaProvider{})
	params := map[string]interface{}{
		"prompt":  "Test prompt",
		"tools":   []interface{}{"tool1", "tool2"},
		"timeout": "5m",
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = tool.ValidateParameters(params)
	}
}

func BenchmarkDelegateTaskTool_GetOpenAISchema(b *testing.B) {
	tool := NewDelegateTaskTool(&mockSchemaProvider{})

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = tool.GetOpenAISchema()
	}
}

// Ensure mock implements the interface at compile time
var _ toolSchemaProvider = (*mockSchemaProvider)(nil)

// Test that ProcessToolCall error is properly typed
func TestMockSchemaProvider_ProcessToolCall(t *testing.T) {
	expectedErr := errors.New("tool call failed")
	mock := &mockSchemaProvider{callError: expectedErr}

	result, err := mock.ProcessToolCall(context.Background(), llms.ToolCall{
		FunctionCall: &llms.FunctionCall{Name: "test"},
	})

	assert.Nil(t, result)
	assert.ErrorIs(t, err, expectedErr)
}

// -------------------- Subagent duration observation tests --------------------

// subagentSampleCount reads the sample count of the
// subagent_duration_seconds histogram at the given label tuple. The
// WithLabelValues call is idempotent: it creates the series on first
// access and returns the existing one thereafter, so the before/after
// delta correctly isolates the observation under test even though the
// collector lives on the global registry.
func subagentSampleCount(t *testing.T, agentName string) uint64 {
	t.Helper()
	pb := &dto.Metric{}
	err := metrics.SubagentDurationSeconds.WithLabelValues("test-backend", agentName, "false", "none").(prometheus.Metric).Write(pb)
	require.NoError(t, err)
	return pb.GetHistogram().GetSampleCount()
}

func TestObserveSubagentDuration_RecordsWithLabels(t *testing.T) {
	const backend = "test-backend"
	const agentName = "code-reviewer"
	result := &agentpool.AgentResult{Duration: 5 * time.Second}

	before := subagentSampleCount(t, agentName)
	observeSubagentDuration(result, backend, agentName)
	after := subagentSampleCount(t, agentName)

	assert.Equal(t, uint64(1), after-before,
		"one observation expected for the given label set")
}

func TestObserveSubagentDuration_DefaultAgentLabel(t *testing.T) {
	const backend = "test-backend"
	const agentName = "general_purpose"
	result := &agentpool.AgentResult{Duration: 3 * time.Second}

	before := subagentSampleCount(t, agentName)
	observeSubagentDuration(result, backend, agentName)
	after := subagentSampleCount(t, agentName)

	assert.Equal(t, uint64(1), after-before,
		"the general_purpose sentinel label must be observable")
}

func TestObserveSubagentDuration_NilResultSkips(t *testing.T) {
	const backend = "test-backend"
	const agentName = "nil-test"

	before := subagentSampleCount(t, agentName)
	observeSubagentDuration(nil, backend, agentName)
	after := subagentSampleCount(t, agentName)

	assert.Equal(t, uint64(0), after-before,
		"nil result must not produce an observation")
}

func TestObserveSubagentDuration_ZeroDurationSkips(t *testing.T) {
	const backend = "test-backend"
	const agentName = "zero-dur"
	result := &agentpool.AgentResult{Duration: 0}

	before := subagentSampleCount(t, agentName)
	observeSubagentDuration(result, backend, agentName)
	after := subagentSampleCount(t, agentName)

	assert.Equal(t, uint64(0), after-before,
		"zero duration must not produce an observation")
}

func TestObserveSubagentDuration_FailurePathStillObserves(t *testing.T) {
	const backend = "test-backend"
	const agentName = "failed-run"
	result := &agentpool.AgentResult{
		Duration: 7 * time.Second,
		Error:    errors.New("execution failed"),
	}

	before := subagentSampleCount(t, agentName)
	observeSubagentDuration(result, backend, agentName)
	after := subagentSampleCount(t, agentName)

	assert.Equal(t, uint64(1), after-before,
		"failed runs with positive duration must still be observed")
}

// nonReadyManager is a Manager stub whose Build succeeds with a non-Ready
// status, so the fork builder takes the not-Ready fallback arm. Only the two
// methods the fork path calls are implemented; the rest come from the
// embedded interface and are never reached.
type nonReadyManager struct {
	ctxbuild.Manager
}

func (nonReadyManager) Build(ctx context.Context, chatID int64) (*ctxbuild.BuildResult, error) {
	return &ctxbuild.BuildResult{Status: ctxbuild.BuildStatusPendingCompaction}, nil
}

func (nonReadyManager) BuildMinimal(systemPrompt, userPrompt string) []llms.MessageContent {
	return []llms.MessageContent{
		{Role: llms.ChatMessageTypeSystem, Parts: []llms.ContentPart{llms.TextContent{Text: systemPrompt}}},
		{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{llms.TextContent{Text: userPrompt}}},
	}
}

// TestBuildForkContext_ReportsForkOnReadyBuild: a Ready Build reports the
// fork mode and produces the fork shape (shared prefix plus the task prompt
// as the trailing human message).
func TestBuildForkContext_ReportsForkOnReadyBuild(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{})

	bkt := newForkBucket()
	bkt.messages = []*models.Message{{Role: "user", Text: "hello from main chat"}}
	repo := &mockRepo{bucket: bkt}

	tool := NewDelegateTaskTool(&mockSchemaProvider{repo: repo})
	forkMgr := ctxwiring.NewManager(repo, false, requeststate.ScopeSubagentLeaf)

	mode, msgs, _, forkErr := tool.buildForkContext(contextWithChatID(4242), forkMgr, "", nil, "FORK-TASK-PROMPT")
	if forkErr != nil {
		t.Fatalf("fork context: %v", forkErr)
	}
	assert.Equal(t, constructionFork, mode)
	require.NotEmpty(t, msgs)
	last := msgs[len(msgs)-1]
	assert.Equal(t, llms.ChatMessageTypeHuman, last.Role)
	assert.Equal(t, "FORK-TASK-PROMPT", msgText(last))
}

// TestBuildForkContext_ReportsIsolatedOnNilRepository: an unavailable
// repository reports the isolated mode.
func TestBuildForkContext_ReportsIsolatedOnNilRepository(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{})

	tool := NewDelegateTaskTool(&mockSchemaProvider{})
	mgr := ctxwiring.NewManager(nil, false, requeststate.ScopeSubagentLeaf)

	mode, msgs, _, forkErr := tool.buildForkContext(contextWithChatID(8080), mgr, "", nil, "prompt")
	if forkErr != nil {
		t.Fatalf("fork context: %v", forkErr)
	}
	assert.Equal(t, constructionIsolated, mode)
	require.NotEmpty(t, msgs)
}

// TestBuildForkContext_ReportsIsolatedOnMissingChatID: a request context
// without a chat ID reports the isolated mode.
func TestBuildForkContext_ReportsIsolatedOnMissingChatID(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{})

	repo := &mockRepo{bucket: newForkBucket()}
	tool := NewDelegateTaskTool(&mockSchemaProvider{repo: repo})
	forkMgr := ctxwiring.NewManager(repo, false, requeststate.ScopeSubagentLeaf)

	mode, msgs, _, forkErr := tool.buildForkContext(context.Background(), forkMgr, "", nil, "prompt")
	if forkErr != nil {
		t.Fatalf("fork context: %v", forkErr)
	}
	assert.Equal(t, constructionIsolated, mode)
	require.NotEmpty(t, msgs)
}

// TestBuildForkContext_ReportsIsolatedOnBuildError: a Build error reports
// the isolated mode.
func TestBuildForkContext_ReportsIsolatedOnBuildError(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{})

	repo := &mockRepo{
		bucket:    newForkBucket(),
		getBktErr: fmt.Errorf("bucket unreadable: disk on fire"),
	}
	tool := NewDelegateTaskTool(&mockSchemaProvider{repo: repo})
	forkMgr := ctxwiring.NewManager(repo, false, requeststate.ScopeSubagentLeaf)

	mode, msgs, _, forkErr := tool.buildForkContext(contextWithChatID(9090), forkMgr, "", nil, "prompt")
	if forkErr != nil {
		t.Fatalf("fork context: %v", forkErr)
	}
	assert.Equal(t, constructionIsolated, mode)
	require.NotEmpty(t, msgs)
}

// TestBuildForkContext_ReportsIsolatedOnNonReadyStatus: a Build that
// succeeds with a non-Ready status (pending compaction) reports the isolated
// mode — a distinct trigger from a Build error.
func TestBuildForkContext_ReportsIsolatedOnNonReadyStatus(t *testing.T) {
	setupForkConfig(t)
	seedForkSkills(t, map[string]string{})

	repo := &mockRepo{bucket: newForkBucket()}
	tool := NewDelegateTaskTool(&mockSchemaProvider{repo: repo})

	mode, msgs, _, forkErr := tool.buildForkContext(contextWithChatID(9191), nonReadyManager{}, "", nil, "prompt")
	if forkErr != nil {
		t.Fatalf("fork context: %v", forkErr)
	}
	assert.Equal(t, constructionIsolated, mode)
	require.NotEmpty(t, msgs)
}

// TestSubagentExcludedTools_SingleSourceAcrossConsumers: filtering by the
// shared exclusion list removes exactly that list and nothing else, so wire
// visibility and the list can never drift apart.
func TestSubagentExcludedTools_SingleSourceAcrossConsumers(t *testing.T) {
	names := []string{"agent", "delegate_task", "orchestrator_status", "web_search", "zz_custom_tool"}
	tools := make([]llms.Tool, 0, len(names))
	for _, name := range names {
		tools = append(tools, llms.Tool{Type: "function", Function: &llms.FunctionDefinition{Name: name}})
	}
	schemas := &mockSchemaProvider{tools: tools}

	got := schemas.GetFilteredToolSchemas(lightweight.SubagentExcludedTools...)

	gotNames := toolNames(got)
	for _, excluded := range lightweight.SubagentExcludedTools {
		assert.NotContains(t, gotNames, excluded)
	}
	assert.ElementsMatch(t, []string{"web_search", "zz_custom_tool"}, gotNames)
}

// TestDelegateTaskTool_DescriptionListsExcludedTools: the description prose
// is derived from the shared exclusion list, so every excluded name appears
// and the rendered enumeration matches the list exactly.
func TestDelegateTaskTool_DescriptionListsExcludedTools(t *testing.T) {
	desc := NewDelegateTaskTool(&mockSchemaProvider{}).Description()
	for _, name := range lightweight.SubagentExcludedTools {
		assert.Contains(t, desc, name)
	}
	expectedSentence := fmt.Sprintf("The sub-agent has access to most tools (except %s).", strings.Join(lightweight.SubagentExcludedTools, ", "))
	assert.Contains(t, desc, expectedSentence)

	// Fork mode is the one delegated surface allowed to execute image
	// generation; the exception is a separate sentence so the exact
	// exclusion sentence above stays stable.
	assert.Contains(t, desc, "Fork mode (fork_context: true) additionally permits image_generation.")
}

// --- metrics assertion matrix -----------------------------------------------

// tupleValue returns the current counter value for one exact label tuple.
// Calling WithLabelValues lazily creates the series at 0, which keeps the
// before/after delta pattern valid.
func tupleValue(chatID, result string) float64 {
	return testutil.ToFloat64(metrics.ToolCallsTotal.WithLabelValues(chatID, "delegate_task", result))
}

// sumDelegateTaskCalls sums every tool_calls_total sample whose tool label
// is delegate_task, across all chat_id and result values.
func sumDelegateTaskCalls(t *testing.T) float64 {
	t.Helper()
	mfs, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	var sum float64
	for _, mf := range mfs {
		if mf.GetName() != "tool_calls_total" {
			continue
		}
		for _, m := range mf.GetMetric() {
			for _, lp := range m.GetLabel() {
				if lp.GetName() == "tool" && lp.GetValue() == "delegate_task" {
					sum += m.GetCounter().GetValue()
				}
			}
		}
	}
	return sum
}

// TestDelegateTaskTool_MetricIncrements drives the instrumented Call through
// the completed leaf path and the early-error paths, asserting each
// invocation increments metrics.ToolCallsTotal exactly once with the exact
// expected label tuple. The completed path runs the real leaf pipeline
// against an in-process fake OpenAI server (no external LLM): the pool
// singleton executes the lightweight agent, whose single GenerateContent is
// served by the local server. Every subtest uses before/after deltas because
// all subtests share the process-global registry; the per-tool whole-vector
// sum guards against double counting.
func TestDelegateTaskTool_MetricIncrements(t *testing.T) {
	setupForkConfig(t)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{
			"id": "chatcmpl-metric-matrix",
			"object": "chat.completion",
			"created": 1700000000,
			"model": "test-model",
			"choices": [
				{
					"index": 0,
					"message": {"role": "assistant", "content": "matrix leaf answer"},
					"finish_reason": "stop"
				}
			],
			"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
		}`)
	}))
	t.Cleanup(server.Close)

	fakeLLM, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL(server.URL),
		openai.WithToken("test-key"),
	)
	require.NoError(t, err)

	registry := core.GetBackendRegistry()
	modelCfg := config.ModelConfig{
		Name:   "test-model",
		Model:  "test-model",
		URL:    server.URL,
		APIKey: "test-key",
	}
	require.NoError(t, registry.RegisterBackend("metric-matrix-agent", modelCfg, true, models.ModelPurposeAgent, fakeLLM))
	t.Cleanup(func() { _ = registry.RemoveBackend("metric-matrix-agent") })

	tool := NewDelegateTaskTool(&mockSchemaProvider{})

	requestID := requeststate.GenerateRequestID(123456)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)

	t.Run("leaf answer completes", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "completed")
		beforeAll := sumDelegateTaskCalls(t)

		out, err := tool.Call(ctx, `{"prompt": "answer the matrix question"}`)

		require.NoError(t, err)
		assert.Equal(t, "matrix leaf answer", out)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "completed"))
		assert.Equal(t, beforeAll+1, sumDelegateTaskCalls(t), "exactly one increment per invocation")
	})

	t.Run("empty prompt", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "error")
		beforeAll := sumDelegateTaskCalls(t)

		_, err := tool.Call(ctx, `{"tools": ["tool1"]}`)

		require.Error(t, err)
		assert.Contains(t, err.Error(), "prompt is required")
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "error"))
		assert.Equal(t, beforeAll+1, sumDelegateTaskCalls(t), "exactly one increment per invocation")
	})

	// A chat-less isolated run succeeds and lands on the reserved "unknown"
	// chat label: the isolated construction and the leaf run never need a
	// chat ID, so the exit classifies to completed.
	t.Run("sentinel: chat-less isolated context", func(t *testing.T) {
		beforeTuple := tupleValue("unknown", "completed")
		beforeAll := sumDelegateTaskCalls(t)

		_, err := tool.Call(context.Background(), `{"prompt": "chatless matrix run"}`)

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("unknown", "completed"))
		assert.Equal(t, beforeAll+1, sumDelegateTaskCalls(t), "exactly one increment per invocation")
	})
}

type invalidHistoryManager struct {
	ctxbuild.Manager
	err error
}

func (m invalidHistoryManager) Build(context.Context, int64) (*ctxbuild.BuildResult, error) {
	return nil, m.err
}

func TestForkContextRejectsInvalidHistory(t *testing.T) {
	repo := &mockRepo{bucket: newForkBucket()}
	tool := NewDelegateTaskTool(&mockSchemaProvider{repo: repo})
	for _, cause := range []error{messagestorage.ErrInvalidRecord, messagestorage.ErrUnsupportedProjection} {
		mode, history, _, err := tool.buildForkContext(contextWithChatID(123), invalidHistoryManager{err: fmt.Errorf("wrapped: %w", cause)}, "", nil, "task")
		require.ErrorIs(t, err, cause)
		require.Equal(t, constructionFork, mode)
		require.Empty(t, history)
	}
}

func TestDelegateTask_ForkBackendModeAndErrors(t *testing.T) {
	setupForkConfig(t)
	parentRequests := registerLeafCompactionBackend(t, "mode-matrix-parent", 200000, 0, models.ModelPurposeChat,
		func(w http.ResponseWriter, _ *http.Request) {
			http.Error(w, "unexpected call to the parent backend", http.StatusInternalServerError)
		})
	agentRequests := registerLeafCompactionBackend(t, "mode-matrix-agent", 100000, 0, models.ModelPurposeAgent,
		func(w http.ResponseWriter, _ *http.Request) {
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprint(w, leafAgentFinalResponse)
		})
	registry := core.GetBackendRegistry()
	parent, err := registry.GetBackend("mode-matrix-parent")
	require.NoError(t, err)
	agent, err := registry.GetBackend("mode-matrix-agent")
	require.NoError(t, err)
	foreign, err := messagestorage.NewGeneration(models.Message{}, agent.ChatOrigin(), []json.RawMessage{
		json.RawMessage(`{"role":"assistant","content":"foreign reply","reasoning_content":"foreign reasoning"}`),
	}, nil)
	require.NoError(t, err)
	portable := newForkBucket()
	portable.messages = []*models.Message{{Role: "user", Text: "PORTABLE-HISTORY"}}
	invalid := newForkBucket()
	invalid.messages = []*models.Message{{StorageRecord: []byte(`{"v":99}`)}}
	incompatible := newForkBucket()
	incompatible.messages = []*models.Message{&foreign}
	readyRepo := &mockRepo{bucket: portable}
	unavailableRepo := &mockRepo{getBktErr: errors.New("bucket unavailable")}

	const isolatedInput = `{"prompt":"mode matrix task"}`
	const forkInput = `{"prompt":"mode matrix task","fork_context":true}`
	withChat := contextWithChatID(6990)
	withParent := core.WithToolBackend(requeststate.WithToolScope(withChat, requeststate.ScopeMain), parent, parent.GetScaledParameters(0))
	withNestedScope := requeststate.WithToolScope(withParent, requeststate.ScopeSubagentLeaf)
	for _, tt := range []struct {
		name      string
		ctx       context.Context
		repo      models.Repository
		input     string
		wantErr   string
		wantCause error
	}{
		{name: "isolated ignores parent", ctx: withParent, repo: readyRepo, input: isolatedInput},
		{name: "missing repository", ctx: withChat, input: forkInput},
		{name: "missing chat ID", ctx: t.Context(), repo: readyRepo, input: forkInput},
		{name: "unavailable history without parent", ctx: withChat, repo: unavailableRepo, input: forkInput},
		{name: "unavailable history with parent", ctx: withParent, repo: unavailableRepo, input: forkInput},
		{name: "unavailable history on nested surface", ctx: withNestedScope, repo: unavailableRepo, input: forkInput},
		{name: "ready history without parent", ctx: withChat, repo: readyRepo, input: forkInput, wantErr: "calling backend is missing"},
		{name: "ready history with nil parent", ctx: core.WithToolBackend(withChat, nil, core.ScaledParameters{}), repo: readyRepo, input: forkInput, wantErr: "calling backend is missing"},
		{name: "ready history on nested surface", ctx: withNestedScope, repo: readyRepo, input: forkInput, wantErr: "calling backend is missing"},
		{name: "invalid record without parent", ctx: withChat, repo: &mockRepo{bucket: invalid}, input: forkInput, wantErr: "invalid fork history", wantCause: messagestorage.ErrInvalidRecord},
		{name: "incompatible reasoning", ctx: withParent, repo: &mockRepo{bucket: incompatible}, input: forkInput, wantErr: "invalid fork history", wantCause: messagestorage.ErrUnsupportedProjection},
	} {
		t.Run(tt.name, func(t *testing.T) {
			pool := agentpool.GetManager().Pool()
			require.NotNil(t, pool)
			beforeSubmitted := pool.Stats().SubmittedTasks
			beforeCalls := len(agentRequests.all())
			tool := NewDelegateTaskTool(&mockSchemaProvider{repo: tt.repo, tools: seededSortedTools()})

			_, err := tool.Call(tt.ctx, tt.input)

			assert.Empty(t, parentRequests.all())
			calls := agentRequests.all()[beforeCalls:]
			if tt.wantErr != "" {
				require.ErrorContains(t, err, tt.wantErr)
				if tt.wantCause != nil {
					require.ErrorIs(t, err, tt.wantCause)
				}
				assert.Empty(t, calls)
				assert.Equal(t, beforeSubmitted, pool.Stats().SubmittedTasks)
				return
			}
			require.NoError(t, err)
			require.Len(t, calls, 1)
			assert.Contains(t, calls[0], "mode-matrix-agent")
			assert.Contains(t, calls[0], "mode matrix task")
			assert.Contains(t, calls[0], "get_weather")
			assert.NotContains(t, calls[0], "send_message")
			assert.NotContains(t, calls[0], "PORTABLE-HISTORY")
		})
	}
}

func (b *forkBucket) ReadCompactionState(keys []string) ([]*models.Message, map[string][]byte, string, error) {
	values := make(map[string][]byte, len(keys))
	for _, key := range keys {
		values[key] = append([]byte(nil), b.data[key]...)
	}
	return append([]*models.Message(nil), b.messages...), values, "fixture", nil
}

func (b *forkBucket) CommitCompactionState(_ []*models.Message, _ map[string][]byte, _ string, _ []*models.Message, _ map[string][]byte) error {
	return fmt.Errorf("this context fixture supports read-only builds")
}
