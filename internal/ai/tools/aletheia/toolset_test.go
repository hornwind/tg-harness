package aletheia

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/core"
	solver "github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type rolesetFakeTool struct {
	name    string
	schema  llms.Tool
	raw     string
	callErr error

	calls atomic.Int64
	mu    sync.Mutex
	args  []string
}

func (t *rolesetFakeTool) Name() string        { return t.name }
func (t *rolesetFakeTool) Description() string { return fmt.Sprintf("test role tool %s", t.name) }
func (t *rolesetFakeTool) GetOpenAISchema() llms.Tool {
	return t.schema
}
func (t *rolesetFakeTool) Call(_ context.Context, input string) (string, error) {
	t.calls.Add(1)
	t.mu.Lock()
	t.args = append(t.args, input)
	t.mu.Unlock()
	return t.raw, t.callErr
}

type rolesetCtxKey struct{}

type rolesetCtxFakeTool struct {
	*rolesetFakeTool
	lastCtx context.Context
}

func (t *rolesetCtxFakeTool) Call(ctx context.Context, input string) (string, error) {
	t.lastCtx = ctx
	return t.rolesetFakeTool.Call(ctx, input)
}

type rolesetFakeSource struct {
	names     []string
	tools     map[string]RoleTool
	errs      map[string]error
	lookups   []string
	listCalls int
}

func (s *rolesetFakeSource) ListTools() []string {
	s.listCalls++
	return s.names
}

func (s *rolesetFakeSource) GetTool(name string) (RoleTool, error) {
	s.lookups = append(s.lookups, name)
	return s.tools[name], s.errs[name]
}

func rolesetSchema(name string) llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        name,
			Description: fmt.Sprintf("test role tool %s", name),
			Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
		},
	}
}

func rolesetSource(names ...string) *rolesetFakeSource {
	source := &rolesetFakeSource{
		names: names,
		tools: make(map[string]RoleTool, len(names)),
		errs:  make(map[string]error),
	}
	for _, name := range names {
		source.tools[name] = &rolesetFakeTool{name: name, schema: rolesetSchema(name), raw: "ok"}
	}
	return source
}

func rolesetBackends() resolvedRoleBackends {
	return resolvedRoleBackends{
		generator: &core.Backend{},
		verifier:  &core.Backend{},
		reviser:   &core.Backend{},
	}
}

func rolesetCall(name, args string) llms.ToolCall {
	return llms.ToolCall{
		ID:           "call-1",
		Type:         "function",
		FunctionCall: &llms.FunctionCall{Name: name, Arguments: args},
	}
}

func rolesetNames(tools []llms.Tool) []string {
	names := make([]string, 0, len(tools))
	for _, tool := range tools {
		if tool.Function != nil {
			names = append(names, tool.Function.Name)
		}
	}
	return names
}

func TestRoleExcludedToolsFixedList(t *testing.T) {
	want := []string{
		"aletheia",
		"image_generation",
		"send_message",
		"send_sticker",
		"add_memory",
		"search_nodes",
		"search_memory_facts",
		"get_episodes",
		"delete_entity_edge",
		"get_episode_entities",
		"delete_episode",
		"add_triplet",
		"delete_entity_node",
	}
	assert.Equal(t, want, roleExcludedTools)
	assert.Len(t, roleExcludedTools, 13)

	legacyGraphMemoryTools := []string{
		"add_memory",
		"search_nodes",
		"search_memory_facts",
		"get_episodes",
		"delete_entity_edge",
		"get_episode_entities",
		"delete_episode",
		"add_triplet",
		"delete_entity_node",
	}
	require.Len(t, legacyGraphMemoryTools, 9)
	for _, name := range legacyGraphMemoryTools {
		assert.Contains(t, roleExcludedTools, name)
		assert.True(t, isRoleExcluded(name), name)
	}
	assert.False(t, isRoleExcluded("read_file"))
}

func TestBuildRoleToolsetsSkipsExclusionsBeforeLookup(t *testing.T) {
	source := rolesetSource(
		"aletheia",
		"image_generation",
		"send_message",
		"send_sticker",
		"add_memory",
		"search_nodes",
		"search_memory_facts",
		"get_episodes",
		"delete_entity_edge",
		"get_episode_entities",
		"delete_episode",
		"add_triplet",
		"delete_entity_node",
		"alpha",
		"delegate_task",
		"beta",
	)
	ts, err := buildRoleToolsets(source, rolesetBackends())
	require.NoError(t, err)

	assert.Equal(t, []string{"alpha", "delegate_task", "beta"}, source.lookups)
	assert.Equal(t, []string{"alpha", "delegate_task", "beta"}, rolesetNames(ts.generator.Tools))
	assert.Equal(t, ts.generator.Tools, ts.verifier.Tools)
	assert.Equal(t, ts.generator.Tools, ts.reviser.Tools)
	assert.Empty(t, ts.generator.Catalog)
	assert.Empty(t, ts.verifier.Catalog)
	assert.Empty(t, ts.reviser.Catalog)
	require.NotNil(t, ts.generator.Executor)
	require.NotNil(t, ts.verifier.Executor)
	require.NotNil(t, ts.reviser.Executor)
	assert.NotSame(t, ts.generator.Executor, ts.verifier.Executor)
	assert.NotSame(t, ts.generator.Executor, ts.reviser.Executor)
	assert.NotSame(t, ts.verifier.Executor, ts.reviser.Executor)
	_, ok := ts.generator.Executor.(lightweight.ToolRoundBinder)
	assert.True(t, ok)
	_, ok = ts.verifier.Executor.(lightweight.ToolRoundBinder)
	assert.True(t, ok)
	_, ok = ts.reviser.Executor.(lightweight.ToolRoundBinder)
	assert.True(t, ok)
}

func TestBuildRoleToolsetsRequiresDependencies(t *testing.T) {
	tests := []struct {
		name        string
		make        func() (ToolSource, *rolesetFakeSource, resolvedRoleBackends)
		wantErrPart string
	}{
		{
			name: "nil source",
			make: func() (ToolSource, *rolesetFakeSource, resolvedRoleBackends) {
				return nil, nil, rolesetBackends()
			},
			wantErrPart: "tool source",
		},
		{
			name: "nil generator",
			make: func() (ToolSource, *rolesetFakeSource, resolvedRoleBackends) {
				source := rolesetSource("alpha")
				backends := rolesetBackends()
				backends.generator = nil
				return source, source, backends
			},
			wantErrPart: "generator",
		},
		{
			name: "nil verifier",
			make: func() (ToolSource, *rolesetFakeSource, resolvedRoleBackends) {
				source := rolesetSource("alpha")
				backends := rolesetBackends()
				backends.verifier = nil
				return source, source, backends
			},
			wantErrPart: "verifier",
		},
		{
			name: "nil reviser",
			make: func() (ToolSource, *rolesetFakeSource, resolvedRoleBackends) {
				source := rolesetSource("alpha")
				backends := rolesetBackends()
				backends.reviser = nil
				return source, source, backends
			},
			wantErrPart: "reviser",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			source, fakeSource, backends := tc.make()
			_, err := buildRoleToolsets(source, backends)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantErrPart)
			if fakeSource != nil {
				assert.Zero(t, fakeSource.listCalls)
				assert.Empty(t, fakeSource.lookups)
			}
		})
	}
}

func TestBuildRoleToolsetsEmptyAndUnavailable(t *testing.T) {
	tests := []struct {
		name  string
		build func() ToolSource
	}{
		{
			name:  "empty registry",
			build: func() ToolSource { return rolesetSource() },
		},
		{
			name:  "only excluded names",
			build: func() ToolSource { return rolesetSource(roleExcludedTools...) },
		},
		{
			name: "only tool lookup error",
			build: func() ToolSource {
				source := rolesetSource("broken")
				source.errs["broken"] = errors.New("factory failed")
				return source
			},
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ts, err := buildRoleToolsets(tc.build(), rolesetBackends())
			require.NoError(t, err)
			for role, toolset := range map[string]solver.Toolset{
				"generator": ts.generator,
				"verifier":  ts.verifier,
				"reviser":   ts.reviser,
			} {
				assert.Empty(t, toolset.Tools, role)
				assert.Nil(t, toolset.Executor, role)
				assert.Empty(t, toolset.Catalog, role)
			}
		})
	}
}

func TestBuildRoleToolsetsSkipsMalformedTools(t *testing.T) {
	source := rolesetSource("good", "broken", "nil", "mismatch", "wrongtype", "nofunc", "schemaname")
	source.errs["broken"] = errors.New("factory failed")
	delete(source.tools, "nil")
	source.tools["mismatch"] = &rolesetFakeTool{name: "other", schema: rolesetSchema("mismatch"), raw: "ok"}
	source.tools["wrongtype"] = &rolesetFakeTool{
		name:   "wrongtype",
		schema: llms.Tool{Type: "other", Function: &llms.FunctionDefinition{Name: "wrongtype"}},
		raw:    "ok",
	}
	source.tools["nofunc"] = &rolesetFakeTool{
		name:   "nofunc",
		schema: llms.Tool{Type: "function"},
		raw:    "ok",
	}
	source.tools["schemaname"] = &rolesetFakeTool{
		name:   "schemaname",
		schema: rolesetSchema("other"),
		raw:    "ok",
	}

	ts, err := buildRoleToolsets(source, rolesetBackends())
	require.NoError(t, err)
	assert.Equal(t, []string{"good"}, rolesetNames(ts.generator.Tools))
	assert.Equal(t, []string{"good"}, rolesetNames(ts.verifier.Tools))
	assert.Equal(t, []string{"good"}, rolesetNames(ts.reviser.Tools))
	assert.Equal(t, []string{"good", "broken", "nil", "mismatch", "wrongtype", "nofunc", "schemaname"}, source.lookups)

	for _, name := range []string{"mismatch", "wrongtype", "nofunc", "schemaname"} {
		fake := source.tools[name].(*rolesetFakeTool)
		_, callErr := ts.generator.Executor.ProcessToolCall(t.Context(), rolesetCall(name, "{}"))
		require.Error(t, callErr, name)
		assert.Zero(t, fake.calls.Load(), name)
	}
}

func TestBuildRoleToolsetsSkipsDuplicateNames(t *testing.T) {
	source := rolesetSource("alpha", "alpha", "beta")
	ts, err := buildRoleToolsets(source, rolesetBackends())
	require.NoError(t, err)
	assert.Equal(t, []string{"alpha", "beta"}, source.lookups)
	assert.Equal(t, []string{"alpha", "beta"}, rolesetNames(ts.generator.Tools))
}

func TestDelegationParentFields(t *testing.T) {
	backend := &core.Backend{}
	tools := []llms.Tool{rolesetSchema("probe")}
	parent := delegationParent(backend, tools)
	assert.Same(t, backend, parent.Backend)
	assert.Equal(t, tools, parent.Tools)
	assert.Equal(t, backend.GetScaledParameters(0), parent.Sampling)
	assert.True(t, parent.ReplayReasoning)
	assert.Empty(t, parent.Catalog)
	assert.Nil(t, parent.Intercept)

	temperatures := []float32{0.2, 0.4, 0.8}
	backends := make([]*core.Backend, len(temperatures))
	for i, temperature := range temperatures {
		backends[i] = &core.Backend{}
		backends[i].SetTemperature(temperature)
	}
	for i, b := range backends {
		p := delegationParent(b, tools)
		assert.Same(t, b, p.Backend)
		assert.Equal(t, tools, p.Tools)
		assert.Equal(t, b.GetScaledParameters(0), p.Sampling)
		assert.True(t, p.ReplayReasoning)
		assert.Empty(t, p.Catalog)
		assert.Nil(t, p.Intercept)
		for j, other := range backends {
			if i != j {
				assert.NotEqual(t, other.GetScaledParameters(0), p.Sampling)
			}
		}
	}
}

func TestRestrictedExecutorRefusesUndeclaredBeforeDispatch(t *testing.T) {
	source := rolesetSource("probe")
	probe := source.tools["probe"].(*rolesetFakeTool)
	capture := &rolesetCtxFakeTool{rolesetFakeTool: probe}
	source.tools["probe"] = capture

	declarations, restricted := discoverRoleTools(source)
	require.Len(t, declarations, 1)

	ctx := context.WithValue(t.Context(), rolesetCtxKey{}, "preserved")
	out, err := restricted.ProcessToolCall(ctx, rolesetCall("probe", `{"input":"value"}`))
	require.NoError(t, err)
	assert.Equal(t, "ok", out)
	assert.Equal(t, int64(1), probe.calls.Load())
	require.NotNil(t, capture.lastCtx)
	assert.Equal(t, "preserved", capture.lastCtx.Value(rolesetCtxKey{}))
	require.Len(t, probe.args, 1)
	assert.Equal(t, `{"input":"value"}`, probe.args[0])

	out, err = restricted.ProcessToolCall(t.Context(), rolesetCall("aletheia", `{"problem":"x"}`))
	assert.Nil(t, out)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "aletheia")
	assert.Contains(t, err.Error(), "not available")
	assert.Contains(t, err.Error(), "declared")
	assert.Equal(t, int64(1), probe.calls.Load())

	out, err = restricted.ProcessToolCall(t.Context(), llms.ToolCall{ID: "call-2", Type: "function"})
	assert.Nil(t, out)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "function name")
	assert.Equal(t, int64(1), probe.calls.Load())

	sentinel := errors.New("tool failed")
	failing := &rolesetFakeTool{name: "probe", schema: rolesetSchema("probe"), raw: "partial", callErr: sentinel}
	failingSource := &rolesetFakeSource{
		names: []string{"probe"},
		tools: map[string]RoleTool{"probe": failing},
		errs:  map[string]error{},
	}
	_, failingRestricted := discoverRoleTools(failingSource)
	out, err = failingRestricted.ProcessToolCall(t.Context(), rolesetCall("probe", "{}"))
	assert.Equal(t, "partial", out)
	assert.Equal(t, sentinel, err)
}

func TestRestrictedExecutorPreservesRawStringResults(t *testing.T) {
	rawValues := []string{"hello", `"hello"`, "null", "9007199254740993", `{"a":1}`, ""}
	for _, raw := range rawValues {
		t.Run(fmt.Sprintf("raw=%q", raw), func(t *testing.T) {
			source := rolesetSource("probe")
			probe := source.tools["probe"].(*rolesetFakeTool)
			probe.raw = raw

			declarations, restricted := discoverRoleTools(source)
			require.Len(t, declarations, 1)
			args := fmt.Sprintf(`{"value":%q}`, raw)

			got, err := restricted.ProcessToolCall(t.Context(), rolesetCall("probe", args))
			require.NoError(t, err)
			result, ok := got.(string)
			require.True(t, ok, "direct result type %T", got)
			assert.Equal(t, raw, result)

			ts, err := buildRoleToolsets(source, rolesetBackends())
			require.NoError(t, err)
			got, err = ts.generator.Executor.ProcessToolCall(t.Context(), rolesetCall("probe", args))
			require.NoError(t, err)
			result, ok = got.(string)
			require.True(t, ok, "wrapped result type %T", got)
			assert.Equal(t, raw, result)

			require.Len(t, probe.args, 2)
			assert.Equal(t, args, probe.args[0])
			assert.Equal(t, args, probe.args[1])
		})
	}
}

func TestToolRoundBinderVisibilityAndBinding(t *testing.T) {
	source := rolesetSource("probe")
	ts, err := buildRoleToolsets(source, rolesetBackends())
	require.NoError(t, err)
	binder, ok := ts.generator.Executor.(lightweight.ToolRoundBinder)
	require.True(t, ok)

	probe := source.tools["probe"].(*rolesetFakeTool)
	roundA := binder.BindToolRound(lightweight.ToolRound{
		History:         []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeSystem, "round a")},
		ProtectedPrefix: 0,
	})
	roundB := binder.BindToolRound(lightweight.ToolRound{
		History:         []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeSystem, "round b")},
		ProtectedPrefix: 1,
	})
	require.NotNil(t, roundA)
	require.NotNil(t, roundB)

	rounds := []struct {
		name     string
		executor lightweight.ToolExecutor
	}{
		{name: "round a", executor: roundA},
		{name: "round b", executor: roundB},
	}
	for _, round := range rounds {
		out, callErr := round.executor.ProcessToolCall(t.Context(), rolesetCall("probe", `{"k":1}`))
		require.NoError(t, callErr, round.name)
		assert.Equal(t, "ok", out, round.name)

		before := probe.calls.Load()
		_, callErr = round.executor.ProcessToolCall(t.Context(), rolesetCall("aletheia", `{}`))
		require.Error(t, callErr, round.name)
		assert.Equal(t, before, probe.calls.Load(), round.name)
	}

	out, err := ts.generator.Executor.ProcessToolCall(t.Context(), rolesetCall("probe", `{"k":2}`))
	require.NoError(t, err)
	assert.Equal(t, "ok", out)
	assert.Equal(t, int64(3), probe.calls.Load())
}

func TestExecutorConcurrentCalls(t *testing.T) {
	source := rolesetSource("probe")
	ts, err := buildRoleToolsets(source, rolesetBackends())
	require.NoError(t, err)
	binder, ok := ts.generator.Executor.(lightweight.ToolRoundBinder)
	require.True(t, ok)
	probe := source.tools["probe"].(*rolesetFakeTool)

	const workers = 32
	mismatches := make(chan error, workers)
	var refusals atomic.Int64
	var wg sync.WaitGroup
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			executor := ts.generator.Executor
			if i%2 == 1 {
				executor = binder.BindToolRound(lightweight.ToolRound{
					History:         []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeSystem, "sys")},
					ProtectedPrefix: 0,
				})
			}
			out, callErr := executor.ProcessToolCall(t.Context(), rolesetCall("probe", fmt.Sprintf(`{"worker":%d}`, i)))
			if callErr != nil || out != "ok" {
				mismatches <- fmt.Errorf("worker %d declared call: result=%v err=%v", i, out, callErr)
				return
			}
			if _, callErr := executor.ProcessToolCall(t.Context(), rolesetCall("aletheia", "{}")); callErr == nil {
				mismatches <- fmt.Errorf("worker %d undeclared call was not refused", i)
				return
			}
			refusals.Add(1)
		}(i)
	}
	wg.Wait()
	close(mismatches)
	for mismatch := range mismatches {
		t.Error(mismatch)
	}
	assert.Equal(t, int64(workers), probe.calls.Load())
	assert.Equal(t, int64(workers), refusals.Load())
}

func TestDirectVsDeferredSurfaceAsymmetry(t *testing.T) {
	broadNames := []string{
		"delegate_task",
		"agent",
		"orchestrator_status",
		"orchestrator_stop",
		"search_tools",
		"call_tool",
		"read_file",
	}
	names := append(slices.Clone(roleExcludedTools), broadNames...)
	source := rolesetSource(names...)
	ts, err := buildRoleToolsets(source, rolesetBackends())
	require.NoError(t, err)

	declared := rolesetNames(ts.generator.Tools)
	for _, name := range broadNames {
		assert.Contains(t, declared, name)
	}
	for _, excluded := range roleExcludedTools {
		assert.NotContains(t, declared, excluded)
		_, callErr := ts.generator.Executor.ProcessToolCall(t.Context(), rolesetCall(excluded, "{}"))
		require.Error(t, callErr, excluded)
		assert.Zero(t, source.tools[excluded].(*rolesetFakeTool).calls.Load(), excluded)
	}

	for _, name := range []string{"send_message", "send_sticker"} {
		assert.NotContains(t, declared, name)
		_, callErr := ts.generator.Executor.ProcessToolCall(t.Context(), rolesetCall(name, "{}"))
		require.Error(t, callErr, name)
		assert.Zero(t, source.tools[name].(*rolesetFakeTool).calls.Load(), name)
	}

	var missing []string
	for _, excluded := range roleExcludedTools {
		if !slices.Contains(lightweight.SubagentExcludedTools, excluded) {
			missing = append(missing, excluded)
		}
	}
	assert.Empty(t, missing, "SubagentExcludedTools must cover every role-excluded tool")
	assert.Contains(t, lightweight.SubagentExcludedTools, "aletheia")
}

func TestLazyResolutionAfterLaterRegistration(t *testing.T) {
	source := rolesetSource("alpha")
	first, err := buildRoleToolsets(source, rolesetBackends())
	require.NoError(t, err)
	assert.Equal(t, []string{"alpha"}, rolesetNames(first.generator.Tools))

	source.names = append(source.names, "beta")
	source.tools["beta"] = &rolesetFakeTool{name: "beta", schema: rolesetSchema("beta"), raw: "ok"}
	second, err := buildRoleToolsets(source, rolesetBackends())
	require.NoError(t, err)
	assert.Equal(t, []string{"alpha", "beta"}, rolesetNames(second.generator.Tools))
	assert.Equal(t, 2, source.listCalls)
}
