package cron

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/tasktool"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// cronProtectedOverrides mirrors the delegatetask parity table: every name
// the guard set newly protects, table-driven below with a fitting MCP
// candidate keeping FINAL nonempty.
var cronProtectedOverrides = []string{
	"context_compaction",
	"attach_files",
	"image_generation",
	"aletheia_solve",
}

// cronSchemaTool is one fixture native declaration.
func cronSchemaTool(name string) llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        name,
			Description: "cron catalog wiring fixture",
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
			},
		},
	}
}

// AgentExecutorCapture records the last submitted task and context so both
// the run history (the cron catalog) and the LLM options (the cron schema
// array) can be asserted.
type AgentExecutorCapture struct {
	ctx  context.Context
	task *AgentTask
}

func (e *AgentExecutorCapture) Submit(ctx context.Context, task *AgentTask) error {
	e.ctx = ctx
	e.task = task
	return nil
}

func (e *AgentExecutorCapture) Pool() *agentpool.AgentPool { return nil }

// cronFixtureTool adapts one fixture declaration to toolsearch.ToolView.
type cronFixtureTool struct{ tool llms.Tool }

func (t cronFixtureTool) Description() string {
	if t.tool.Function == nil {
		return ""
	}
	return t.tool.Function.Description
}

func (t cronFixtureTool) GetOpenAISchema() llms.Tool { return t.tool }

// cronFixtureView is the minimal registry view finalization consumes: the
// fixture natives, name-sorted like registry emission.
type cronFixtureView struct {
	tools []llms.Tool
}

func (v *cronFixtureView) ListTools() []string {
	names := make([]string, 0, len(v.tools))
	for _, schema := range v.tools {
		if schema.Function != nil {
			names = append(names, schema.Function.Name)
		}
	}
	slices.Sort(names)
	return names
}

func (v *cronFixtureView) GetOpenAISchemas() []llms.Tool { return v.tools }

func (v *cronFixtureView) GetToolView(name string) (toolsearch.ToolView, error) {
	for _, schema := range v.tools {
		if schema.Function != nil && schema.Function.Name == name {
			return cronFixtureTool{tool: schema}, nil
		}
	}
	return nil, fmt.Errorf("fixture registry has no tool %q", name)
}

// publishCronSet finalizes the fixture registry exactly like startup would
// (fitting MCP candidate deferred, protected override rejected) and
// publishes the active set; restored on cleanup.
func publishCronSet(t *testing.T, override string) *toolsearch.DeferredSet {
	t.Helper()
	t.Cleanup(func() { toolsearch.SetActive(nil) })

	names := []string{override, "mcp_par_one", "mcp_par_two"}
	toolsList := make([]llms.Tool, 0, len(names))
	for _, name := range names {
		toolsList = append(toolsList, cronSchemaTool(name))
	}
	cfg := config.ToolSearchConfig{Enabled: true, ExtraDeferred: []string{override}}
	set := toolsearch.Finalize(
		cfg,
		toolsearch.DeriveCandidates(&cronFixtureView{tools: toolsList}, cfg),
		toolsearch.ResolvedSummaries{},
		nil,
	)
	require.NotNil(t, set, "the fitting MCP candidates must keep FINAL nonempty")
	assert.False(t, set.IsDeferred(override), "the protected override must stay eager")
	toolsearch.SetActive(set)
	return set
}

// cronMainArray builds the documented main-surface array for the fixture
// registry: every native minus the FINAL members, with the discovery pair
// appended in canonical order.
func cronMainArray(t *testing.T, set *toolsearch.DeferredSet, natives []llms.Tool) []llms.Tool {
	t.Helper()
	main := make([]llms.Tool, 0, len(natives)+2)
	for _, schema := range natives {
		if schema.Function != nil && set.IsDeferred(schema.Function.Name) {
			continue
		}
		main = append(main, schema)
	}
	return append(main, set.PairDeclarations()...)
}

// cronOptionsTools materializes the tools carried by captured LLM options.
func cronOptionsTools(opts []llms.CallOption) []llms.Tool {
	holder := &llms.CallOptions{}
	for _, opt := range opts {
		opt(holder)
	}
	return holder.Tools
}

// assertCronContextParity compares the cron fork prefix, a delegate-fork
// prefix, and the main prefix for the same chat: all three carry the same
// messages, including the catalog, before any caller-specific suffix.
func assertCronContextParity(t *testing.T, repo *mockControllerRepo, chatID int64, cronPrefix []llms.MessageContent) {
	t.Helper()
	mainMgr := ctxwiring.NewManager(repo, false, requeststate.ScopeMain)
	mainRes, err := mainMgr.Build(t.Context(), chatID)
	require.NoError(t, err)
	require.Equal(t, ctxbuild.BuildStatusReady, mainRes.Status)

	forkMgr := ctxwiring.NewManager(repo, false, requeststate.ScopeSubagentLeaf)
	forkRes, err := forkMgr.Build(t.Context(), chatID)
	require.NoError(t, err)
	require.Equal(t, ctxbuild.BuildStatusReady, forkRes.Status)

	require.Len(t, cronPrefix, len(mainRes.Messages),
		"the cron fork prefix length must equal the main Build output length")
	for i := range mainRes.Messages {
		assert.Equal(t, mainRes.Messages[i].Role, cronPrefix[i].Role, "cron prefix message %d role", i)
		assert.Equal(t, msgText(mainRes.Messages[i]), msgText(cronPrefix[i]), "cron prefix message %d text", i)
	}
	assert.Equal(t, len(forkRes.Messages), len(mainRes.Messages),
		"the delegate fork prefix must match the main prefix message-for-message")
}

// cronNatives builds the name-sorted native fixture array for one override:
// plain builtins, the override, the deferred MCP fixtures, and the four
// task tools the cron adapter excludes.
func cronNatives(override string) []llms.Tool {
	natives := []llms.Tool{
		cronSchemaTool("alpha_builtin"),
		cronSchemaTool(override),
		cronSchemaTool("mcp_par_one"),
		cronSchemaTool("mcp_par_two"),
	}
	for _, name := range tasktool.ToolNames {
		natives = append(natives, cronSchemaTool(name))
	}
	slices.SortFunc(natives, func(a, b llms.Tool) int {
		return strings.Compare(a.Function.Name, b.Function.Name)
	})
	return natives
}

// assertCronArray pins the run's schema array: the main array minus the
// task-tool names and the shared subagent exclusion list, with the pair
// closing in canonical order and the deferred names filtered. The protected
// override stays eager in the deferred corpus, but its schema is withheld
// from the cron wire because the shared list carries it.
func assertCronArray(t *testing.T, set *toolsearch.DeferredSet, override string, natives []llms.Tool, gotTools []llms.Tool) {
	t.Helper()
	mainArray := cronMainArray(t, set, natives)
	wantCron := slices.DeleteFunc(slices.Clone(mainArray), func(schema llms.Tool) bool {
		return schema.Function != nil && (slices.Contains(tasktool.ToolNames, schema.Function.Name) ||
			slices.Contains(lightweight.SubagentExcludedTools, schema.Function.Name))
	})
	assert.Equal(t, wantCron, gotTools,
		"the cron array must equal the main array with the task tools and the shared subagent exclusion list removed")

	gotNames := make([]string, 0, len(gotTools))
	for _, schema := range gotTools {
		require.NotNil(t, schema.Function)
		gotNames = append(gotNames, schema.Function.Name)
	}
	for _, name := range tasktool.ToolNames {
		assert.NotContains(t, gotNames, name)
	}
	assert.Equal(t, "search_tools", gotNames[len(gotNames)-2])
	assert.Equal(t, "call_tool", gotNames[len(gotNames)-1])
	assert.NotContains(t, gotNames, "mcp_par_one", "deferred names are filtered identically")
	assert.NotContains(t, gotNames, "mcp_par_two", "deferred names are filtered identically")
	assert.NotContains(t, gotNames, override,
		"the protected override stays eager in the deferred corpus; the shared subagent list withholds its schema from the cron wire")
}

// TestCronForkCatalogParity pins, for every newly protected override, that
// the cron fork context prefix (catalog included) is byte-identical to the
// main and delegate-fork prefixes, and that the cron schema array equals
// the main array with the four task tools and the shared subagent exclusion
// list removed, with identical deferred filtering and pair order.
func TestCronForkCatalogParity(t *testing.T) {
	for _, override := range cronProtectedOverrides {
		t.Run(override, func(t *testing.T) {
			setupTestConfig(t)
			seedSkills(t, map[string]string{})
			set := publishCronSet(t, override)

			repo := newMockControllerRepo()
			seedHistory(t, repo, "701", &models.Message{Role: "user", Text: "cron history marker"})
			runBucket, _ := repo.GetRunBucket("chat-701")
			run := &models.Run{
				ID:            "run-catalog-fork",
				ChatID:        701,
				JobName:       "catalog-job",
				Status:        models.StatusPending,
				Prompt:        "cron task",
				RunAsSubagent: true,
				ForkContext:   true,
			}
			runBucket.(*mockControllerRunBucket).addRun(run)

			natives := cronNatives(override)
			mainArray := cronMainArray(t, set, natives)
			adapterTools := slices.DeleteFunc(slices.Clone(mainArray), func(schema llms.Tool) bool {
				return schema.Function != nil && slices.Contains(tasktool.ToolNames, schema.Function.Name)
			})

			executor := &AgentExecutorCapture{}
			ctrl, err := NewController(
				DefaultControllerConfig(),
				repo,
				make(chan struct{}, 1),
				&mockBackendRegistry{backend: &mockLLMBackend{llm: &mockLLM{}}},
				&mockToolExecutor{tools: adapterTools},
				newMockResponseSender(),
				newMockPromptSubmitter(),
				executor,
				newMockAgentResolver(),
			)
			require.NoError(t, err)
			ctrl.ctx, ctrl.cancel = context.WithCancel(t.Context())
			defer ctrl.cancel()

			ctrl.processSubagentFlow(run, runBucket)

			require.NotNil(t, executor.task, "the run must have submitted an agent task")
			history := *executor.task.History
			require.NotEmpty(t, history)

			// The cron suffix (agent message, skills, final prompt) is
			// caller-specific: strip the final human prompt for the shared
			// prefix comparison.
			assert.Equal(t, llms.ChatMessageTypeHuman, history[len(history)-1].Role)
			shared := history[:len(history)-1]
			assertCronContextParity(t, repo, 701, shared)

			// The catalog itself is present and identical to the main-scope
			// rendering.
			catalog := set.Catalog(requeststate.ScopeMain)
			require.NotEmpty(t, catalog)
			found := false
			for _, mc := range shared {
				if msgText(mc) == catalog {
					found = true
				}
			}
			assert.True(t, found, "the shared cron prefix must carry the catalog verbatim")

			assertCronArray(t, set, override, natives, cronOptionsTools(executor.task.LLMOptions))
		})
	}
}

// TestCronIsolatedCatalogUsesCronScope pins the isolated branch: the run's
// BuildMinimal history carries the cron-scope catalog between the reminder
// and the task prompt, and the run's schema array equals the main array
// with the task-tool names and the shared subagent exclusion list removed.
func TestCronIsolatedCatalogUsesCronScope(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})
	set := publishCronSet(t, "context_compaction")

	repo := newMockControllerRepo()
	runBucket, _ := repo.GetRunBucket("chat-702")
	run := &models.Run{
		ID:            "run-catalog-iso",
		ChatID:        702,
		JobName:       "catalog-job",
		Status:        models.StatusPending,
		Prompt:        "isolated cron task",
		RunAsSubagent: true,
		ForkContext:   false,
	}
	runBucket.(*mockControllerRunBucket).addRun(run)

	const override = "context_compaction"
	natives := cronNatives(override)
	mainArray := cronMainArray(t, set, natives)
	adapterTools := slices.DeleteFunc(slices.Clone(mainArray), func(schema llms.Tool) bool {
		return schema.Function != nil && slices.Contains(tasktool.ToolNames, schema.Function.Name)
	})
	adapter := &mockToolExecutor{tools: adapterTools}

	executor := &AgentExecutorCapture{}
	ctrl, err := NewController(
		DefaultControllerConfig(),
		repo,
		make(chan struct{}, 1),
		&mockBackendRegistry{backend: &mockLLMBackend{llm: &mockLLM{}}},
		adapter,
		newMockResponseSender(),
		newMockPromptSubmitter(),
		executor,
		newMockAgentResolver(),
	)
	require.NoError(t, err)
	ctrl.ctx, ctrl.cancel = context.WithCancel(t.Context())
	defer ctrl.cancel()

	ctrl.processSubagentFlow(run, runBucket)

	require.NotNil(t, executor.task, "the run must have submitted an agent task")
	history := *executor.task.History
	require.NotEmpty(t, history)

	// BuildMinimal shape: system prompt first, task prompt last, catalog
	// between the reminder and the task.
	assert.Equal(t, llms.ChatMessageTypeSystem, history[0].Role)
	assert.Equal(t, llms.ChatMessageTypeHuman, history[len(history)-1].Role)
	assert.Equal(t, "isolated cron task", msgText(history[len(history)-1]))

	catalog := set.Catalog(requeststate.ScopeCron)
	require.NotEmpty(t, catalog)
	assert.Equal(t, catalog, set.Catalog(requeststate.ScopeMain),
		"the guard set keeps cron and main eligibility equal")
	catalogIdx := -1
	for i, mc := range history {
		if msgText(mc) == catalog {
			catalogIdx = i
			break
		}
	}
	require.GreaterOrEqual(t, catalogIdx, 1, "the catalog must sit after the system prompt")
	require.Less(t, catalogIdx, len(history)-1, "the catalog must precede the task prompt")

	// The schema array the run carries: main minus the task tools and the
	// shared subagent exclusion list, pair appended last in canonical order.
	assertCronArray(t, set, override, natives, cronOptionsTools(executor.task.LLMOptions))
}
