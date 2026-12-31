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
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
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
}

func (m *mockSchemaProvider) GetRepository() models.Repository { return nil }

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

func testDelegateCall(executor toolSchemaProvider) func(context.Context, string) (any, error) {
	parent := Parent{Tools: append(executor.GetFilteredToolSchemas("delegate_task"), NewDelegateTaskTool(executor).GetOpenAISchema())}
	bound := NewExecutionExecutor(parent, executor)
	return func(ctx context.Context, input string) (any, error) {
		return bound.ProcessToolCall(ctx, testDelegateToolCall(input))
	}
}

func testDelegateToolCall(input string) llms.ToolCall {
	return llms.ToolCall{
		ID: "test-delegation", Type: "function",
		FunctionCall: &llms.FunctionCall{Name: "delegate_task", Arguments: input},
	}
}

func TestNewDelegateTaskTool(t *testing.T) {
	t.Run("creates tool with executor", func(t *testing.T) {
		mock := &mockSchemaProvider{}
		tool := NewDelegateTaskTool(mock)

		assert.NotNil(t, tool)
		assert.Equal(t, "delegate_task", tool.Name())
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
	assert.Contains(t, desc, "focused task")
	assert.Contains(t, desc, "wait for its result")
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
	setupForkConfig(t)
	call := testDelegateCall(&mockSchemaProvider{})

	result, err := call(t.Context(), "not valid json")

	assert.Error(t, err)
	assert.Contains(t, err.Error(), "invalid JSON input")
	assert.Nil(t, result)
}

func TestDelegateTaskTool_Call_MissingPrompt(t *testing.T) {
	setupForkConfig(t)
	call := testDelegateCall(&mockSchemaProvider{})

	result, err := call(t.Context(), `{"tools": ["tool1"]}`)

	assert.Error(t, err)
	assert.Contains(t, err.Error(), "prompt is required")
	assert.Nil(t, result)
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
	assert.NotEmpty(t, defaultSystemPrompt)
}

// Test interface compliance
func TestDelegateTaskTool_InterfaceCompliance(t *testing.T) {
	// This test ensures delegateTaskTool implements the expected interfaces
	// The compile-time check at the top of delegatetask.go handles this,
	// but we add this test for documentation purposes.

	tool := NewDelegateTaskTool(&mockSchemaProvider{})

	// Verify langchainToolCore interface methods exist and work
	_ = tool.Name()
	_ = tool.Description()
	_, err := tool.Call(t.Context(), `{"prompt": "test"}`)
	require.Error(t, err, "registry discovery tool cannot dispatch without a bound parent")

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
		DelegateTask:             config.DefaultDelegateTaskConfig(),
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
// cleanup.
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

func TestDelegateTaskTool_DescriptionInheritedAuthority(t *testing.T) {
	desc := NewDelegateTaskTool(&mockSchemaProvider{}).Description()
	assert.Contains(t, desc, "inherit only permitted tools")
	assert.Contains(t, desc, "depth limit")
	assert.NotContains(t, desc, "WILL receive the full conversation history")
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

	call := testDelegateCall(&mockSchemaProvider{})

	requestID := requeststate.GenerateRequestID(123456)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)

	t.Run("leaf answer completes", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "completed")
		beforeAll := sumDelegateTaskCalls(t)

		out, err := call(ctx, `{"prompt": "answer the matrix question"}`)

		require.NoError(t, err)
		assert.Equal(t, "matrix leaf answer", out)
		assert.Equal(t, beforeTuple+1, tupleValue("123456", "completed"))
		assert.Equal(t, beforeAll+1, sumDelegateTaskCalls(t), "exactly one increment per invocation")
	})

	t.Run("empty prompt", func(t *testing.T) {
		beforeTuple := tupleValue("123456", "error")
		beforeAll := sumDelegateTaskCalls(t)

		_, err := call(ctx, `{"tools": ["tool1"]}`)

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

		_, err := call(context.Background(), `{"prompt": "chatless matrix run"}`)

		require.NoError(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("unknown", "completed"))
		assert.Equal(t, beforeAll+1, sumDelegateTaskCalls(t), "exactly one increment per invocation")
	})
}
