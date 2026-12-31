package orchestrator

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/pkg/config"
)

// scopeBridge records the execution scope and the graph-tools grant of every
// tool call forwarded through the session bridge.
type scopeBridge struct {
	*mockBridge
	mu     sync.Mutex
	scopes []requeststate.ToolScope
	grants []bool
}

func (b *scopeBridge) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	scope, ok := requeststate.ToolScopeFromContext(ctx)
	b.mu.Lock()
	if ok {
		b.scopes = append(b.scopes, scope)
	}
	b.grants = append(b.grants, requeststate.GraphToolsGrantFromContext(ctx))
	b.mu.Unlock()
	return b.mockBridge.ProcessToolCall(ctx, tc)
}

func (b *scopeBridge) observed() []requeststate.ToolScope {
	b.mu.Lock()
	defer b.mu.Unlock()
	return append([]requeststate.ToolScope(nil), b.scopes...)
}

// grantsObserved returns the graph-tools grant state of every forwarded tool
// call, in execution order.
func (b *scopeBridge) grantsObserved() []bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return append([]bool(nil), b.grants...)
}

// TestOrchestratorSessionBindsScope verifies that ordinary registry calls
// from the session carry the orchestrator scope.
func TestOrchestratorSessionBindsScope(t *testing.T) {
	const chatID int64 = 403
	llm := &runLLM{responses: []*llms.ContentResponse{
		delegateRound(
			llms.ToolCall{ID: "p1", FunctionCall: &llms.FunctionCall{Name: "scope_probe", Arguments: "{}"}},
		),
		finalAnswer("SESSION-DONE"),
	}}

	bridge := &scopeBridge{mockBridge: &mockBridge{results: map[string]any{
		"scope_probe": "ok",
	}}}

	cfg := config.DefaultOrchestratorConfig()
	cfg.Compaction.Enabled = false
	cfg.MaxIterations = 10
	prev := config.GetConfig()
	config.SetConfig(&config.Config{Orchestrator: cfg})
	t.Cleanup(func() { config.SetConfig(prev) })

	tool := NewTool(bridge)
	rec := &envelopeRecorder{}
	tool.offerCarriage = rec.offer
	tool.resolveBackend = func(core.AgentBackendOptions) (sessionBackend, error) {
		return runBackend{llm: llm, ctxLen: 200000, name: "session-backend"}, nil
	}
	tool.deliveryBackoff = time.Millisecond
	t.Cleanup(tool.Stop)

	ack, err := tool.Call(controlCtx(t, chatID), `{"prompt": "orchestrate"}`)
	require.NoError(t, err)
	assert.Contains(t, ack, "orch_")

	waitEnvelopes(t, rec)

	scopes := bridge.observed()
	require.Len(t, scopes, 1, "the probe must execute once")
	for _, s := range scopes {
		assert.Equal(t, requeststate.ScopeOrchestrator, s)
	}
}

// setAllowDelegated installs the graph-tools delegated switch on a shallow
// copy of the installed root config (a zero config when none is installed),
// leaving every other section untouched, and restores the previous config on
// cleanup. The switch is global state, so tests that use it must not run in
// parallel. Call it after the harness or setup that installs its own root
// config, or that install resets the switch to off.
func setAllowDelegated(t *testing.T, enabled bool) {
	t.Helper()
	prev := config.GetConfig()
	next := config.Config{}
	if prev != nil {
		next = *prev
	}
	next.GraphMemory.AllowDelegated = enabled
	config.SetConfig(&next)
	t.Cleanup(func() { config.SetConfig(prev) })
}

// TestOrchestratorSessionBindsGraphToolsGrant pins the grant wiring at the
// session spawn boundary: the context the session agent executes tools on
// carries the graph-tools grant when graphmemory.allow_delegated is on, and
// never when it is off. The switch-on case only passes if the grant is
// stamped after the session scope, because stamping a scope withdraws any
// earlier grant.
func TestOrchestratorSessionBindsGraphToolsGrant(t *testing.T) {
	for _, tc := range []struct {
		name    string
		enabled bool
	}{
		{name: "switch on grants the session", enabled: true},
		{name: "switch off leaves the session ungranted", enabled: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const chatID int64 = 405
			llm := &runLLM{responses: []*llms.ContentResponse{
				delegateRound(
					llms.ToolCall{ID: "g1", FunctionCall: &llms.FunctionCall{Name: "search_nodes", Arguments: `{"query": "x"}`}},
				),
				finalAnswer("SESSION-DONE"),
			}}

			bridge := &scopeBridge{mockBridge: &mockBridge{results: map[string]any{
				"search_nodes": "graph-result",
			}}}

			cfg := config.DefaultOrchestratorConfig()
			cfg.Compaction.Enabled = false
			cfg.MaxIterations = 10
			prev := config.GetConfig()
			config.SetConfig(&config.Config{Orchestrator: cfg})
			t.Cleanup(func() { config.SetConfig(prev) })
			setAllowDelegated(t, tc.enabled)

			tool := NewTool(bridge)
			rec := &envelopeRecorder{}
			tool.offerCarriage = rec.offer
			tool.resolveBackend = func(core.AgentBackendOptions) (sessionBackend, error) {
				return runBackend{llm: llm, ctxLen: 200000, name: "session-backend"}, nil
			}
			tool.deliveryBackoff = time.Millisecond
			t.Cleanup(tool.Stop)

			ack, err := tool.Call(controlCtx(t, chatID), `{"prompt": "orchestrate"}`)
			require.NoError(t, err)
			assert.Contains(t, ack, "orch_")

			waitEnvelopes(t, rec)

			scopes := bridge.observed()
			grants := bridge.grantsObserved()
			if !tc.enabled {
				assert.Empty(t, grants, "a fabricated graph call must not reach the registry")
				assert.Contains(t, orchestratorMessageTexts(llm.sentMessages()[1]), "unavailable")
				return
			}
			require.Len(t, grants, 1)
			assert.Equal(t, requeststate.ScopeOrchestrator, scopes[0])
			assert.Equal(t, tc.enabled, grants[0])
		})
	}
}

// TestSessionToolsetExclusionTracksGraphToolsSwitch pins the single source
// of the session toolset exclusion: off keeps the whole package list, on
// drops every graph name and keeps the other seven, and neither result
// aliases the package list.
func TestSessionToolsetExclusionTracksGraphToolsSwitch(t *testing.T) {
	off := excludedToolsFor(false)
	assert.Equal(t, orchestratorExcludedTools, off)
	off[0] = "mutated"
	assert.Equal(t, "agent", orchestratorExcludedTools[0], "the off result must be a clone")

	on := excludedToolsFor(true)
	assert.ElementsMatch(t, []string{
		"agent", "aletheia_solve", "image_generation",
		"context_compaction", "orchestrator_status", "orchestrator_stop",
		"attach_files", "send_message", "send_sticker",
	}, on)
	for _, name := range graphtools.ToolNames() {
		assert.NotContains(t, on, name)
	}
	on[0] = "mutated"
	assert.Equal(t, "agent", orchestratorExcludedTools[0], "the on result must not alias the package list")
}
