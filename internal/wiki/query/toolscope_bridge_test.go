package query

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// Bridge failure codes of the call_tool envelope; unexported in toolsearch,
// pinned here by their literal wire values.
const (
	bridgeCodeToolNotFound = "TOOL_NOT_FOUND"
	bridgeCodeExcluded     = "EXCLUDED_ON_SURFACE"
	bridgeCodeNotDeferred  = "TOOL_NOT_DEFERRED"
)

// callEnvelope is the decoded result envelope of one call_tool dispatch.
type callEnvelope struct {
	OK    bool   `json:"ok"`
	Tool  string `json:"tool"`
	Error struct {
		Code    string `json:"code"`
		Message string `json:"message"`
	} `json:"error"`
}

// targetExecutor records the dispatches the bridge actually performed; the
// guarded scenarios must never reach it.
type targetExecutor struct {
	mu     sync.Mutex
	called []string
}

func (e *targetExecutor) ProcessToolCall(_ context.Context, tc llms.ToolCall) (any, error) {
	e.mu.Lock()
	e.called = append(e.called, tc.FunctionCall.Name)
	e.mu.Unlock()
	return "executed", nil
}

func (e *targetExecutor) invocations() []string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]string(nil), e.called...)
}

// fixtureResolver names the tools the bridge's registry-resolution step
// accepts; it satisfies the bridge's resolver seam structurally.
type fixtureResolver struct{ names map[string]bool }

func (r fixtureResolver) Resolve(name string) bool { return r.names[name] }

// newBridgeFixture finalizes one FINAL deferred tool (a name the wiki
// surface excludes) and binds the call_tool bridge to it. extraRegistered
// names pass registry resolution without being FINAL, standing in for eager
// tools.
func newBridgeFixture(t *testing.T, finalName string, extraRegistered ...string) (*toolsearch.CallTool, *targetExecutor) {
	t.Helper()
	cfg := config.ToolSearchConfig{Enabled: true}
	cands := []toolsearch.CandidateMeta{{
		Name:        finalName,
		Description: "Runs a shell command.",
		Parameters: map[string]any{
			"command": map[string]any{"type": "string"},
		},
	}}
	set := toolsearch.Finalize(cfg, cands, nil, nil)
	require.NotNil(t, set, fmt.Sprintf("the %s candidate must be FINAL under the default budgets", finalName))

	names := map[string]bool{finalName: true}
	for _, name := range extraRegistered {
		names[name] = true
	}
	target := &targetExecutor{}
	return toolsearch.NewCallTool(set, target, fixtureResolver{names: names}), target
}

// callToolInput builds the call_tool arguments exactly as the bridge's strict
// parser accepts them: one exact registry name plus one JSON object as a
// string.
func callToolInput(t *testing.T, target string) string {
	t.Helper()
	data, err := json.Marshal(map[string]string{
		"name":           target,
		"arguments_json": fmt.Sprintf(`{"command": %q}`, "echo probe"),
	})
	require.NoError(t, err)
	return string(data)
}

// bridgeProvider routes call_tool to the fixture bridge with the dispatch
// context unchanged and records every envelope the bridge returned.
type bridgeProvider struct {
	bridge *toolsearch.CallTool

	mu        sync.Mutex
	envelopes []string
}

func (p *bridgeProvider) GetFilteredToolSchemas(_ ...string) []llms.Tool { return nil }

func (p *bridgeProvider) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	if tc.FunctionCall == nil || tc.FunctionCall.Name != "call_tool" {
		return "unused", nil
	}
	out, err := p.bridge.Call(ctx, tc.FunctionCall.Arguments)
	p.mu.Lock()
	p.envelopes = append(p.envelopes, out)
	p.mu.Unlock()
	return out, err
}

func (p *bridgeProvider) lastEnvelope(t *testing.T) callEnvelope {
	t.Helper()
	p.mu.Lock()
	defer p.mu.Unlock()
	require.NotEmpty(t, p.envelopes, "the call_tool round must have run")
	var env callEnvelope
	require.NoError(t, json.Unmarshal([]byte(p.envelopes[len(p.envelopes)-1]), &env))
	return env
}

// TestSpawnQueryAgent_BridgeRejectsWikiExcludedFinalTarget pins the closed
// escape end to end: a call_tool dispatched inside the spawned wiki child
// against a FINAL target that the wiki surface excludes is rejected before
// dispatch, whatever scope the parent carried.
func TestSpawnQueryAgent_BridgeRejectsWikiExcludedFinalTarget(t *testing.T) {
	const target = "execute_command"
	bridge, targetExec := newBridgeFixture(t, target)

	model := &scriptedLLM{responses: []*llms.ContentResponse{
		toolCallRound(llms.ToolCall{
			ID:   "call_bridge_1",
			Type: "function",
			FunctionCall: &llms.FunctionCall{
				Name:      "call_tool",
				Arguments: callToolInput(t, target),
			},
		}),
		textRound("answer"),
	}}
	prov := &bridgeProvider{bridge: bridge}

	_, err := spawnQueryAgent(t.Context(), model, llms.ThinkingModeLow, 0, prov, int64(4214), "system", "user")
	require.NoError(t, err)

	env := prov.lastEnvelope(t)
	assert.False(t, env.OK, "the bridge must reject the excluded target, not dispatch it")
	assert.Equal(t, target, env.Tool)
	assert.Equal(t, bridgeCodeExcluded, env.Error.Code)
	assert.Empty(t, targetExec.invocations(), "the excluded target must never execute")
}

// TestSpawnQueryAgent_BridgePrecedenceUnchanged pins the bridge's boundary
// order on a wiki-scoped context: registry resolution, surface exclusion,
// then FINAL membership. The guards drive the bridge directly so they pin
// the order itself and stay green regardless of which spawn path bound the
// scope.
func TestSpawnQueryAgent_BridgePrecedenceUnchanged(t *testing.T) {
	bridge, targetExec := newBridgeFixture(t, "execute_command",
		"mcp_eager_fixture", "shell_info")

	call := func(t *testing.T, target string) callEnvelope {
		t.Helper()
		out, err := bridge.Call(
			requeststate.WithToolScope(t.Context(), requeststate.ScopeWiki),
			callToolInput(t, target),
		)
		require.NoError(t, err)
		var env callEnvelope
		require.NoError(t, json.Unmarshal([]byte(out), &env))
		return env
	}

	t.Run("unknown name is not found before any other check", func(t *testing.T) {
		env := call(t, "never_registered_anywhere")

		assert.False(t, env.OK)
		assert.Equal(t, bridgeCodeToolNotFound, env.Error.Code)
		assert.Empty(t, targetExec.invocations())
	})

	t.Run("registered eager target is refused as not deferred", func(t *testing.T) {
		env := call(t, "mcp_eager_fixture")

		assert.False(t, env.OK)
		assert.Equal(t, bridgeCodeNotDeferred, env.Error.Code)
		assert.Empty(t, targetExec.invocations())
	})

	t.Run("exclusion precedes FINAL-membership reporting", func(t *testing.T) {
		env := call(t, "execute_command")

		assert.False(t, env.OK)
		assert.Equal(t, bridgeCodeExcluded, env.Error.Code)
		assert.Empty(t, targetExec.invocations())
	})

	t.Run("exclusion precedes eager non-deferred reporting", func(t *testing.T) {
		// shell_info resolves and is eager: only the exclusion check running
		// first can report the surface exclusion instead of not-deferred.
		env := call(t, "shell_info")

		assert.False(t, env.OK)
		assert.Equal(t, bridgeCodeExcluded, env.Error.Code)
		assert.Empty(t, targetExec.invocations())
	})
}
