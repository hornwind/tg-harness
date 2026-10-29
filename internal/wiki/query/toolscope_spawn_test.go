package query

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// scopeObservation records the execution scope one dispatched tool call saw.
type scopeObservation struct {
	name  string
	scope requeststate.ToolScope
	ok    bool
}

// scriptedLLM answers with a fixed response sequence: the tool calls of the
// first round are dispatched by the agent loop, then one plain answer ends
// the loop.
type scriptedLLM struct {
	mu        sync.Mutex
	responses []*llms.ContentResponse
	calls     int
}

func (f *scriptedLLM) GenerateContent(_ context.Context, _ []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.calls >= len(f.responses) {
		return nil, fmt.Errorf("scriptedLLM: no scripted response left after %d calls", f.calls)
	}
	resp := f.responses[f.calls]
	f.calls++
	return resp, nil
}

func (f *scriptedLLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	resp, err := f.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}, options...)
	if err != nil {
		return "", err
	}
	return resp.Choices[0].Content, nil
}

func toolCallRound(calls ...llms.ToolCall) *llms.ContentResponse {
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{ToolCalls: calls}}}
}

func textRound(text string) *llms.ContentResponse {
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: text}}}
}

func probeCall(name string) llms.ToolCall {
	return llms.ToolCall{
		ID:           fmt.Sprintf("call_probe_%s", name),
		Type:         "function",
		FunctionCall: &llms.FunctionCall{Name: name, Arguments: "{}"},
	}
}

// scopeProvider records the execution scope of every dispatched tool call.
type scopeProvider struct {
	mu   sync.Mutex
	seen []scopeObservation
}

func (p *scopeProvider) GetFilteredToolSchemas(_ ...string) []llms.Tool { return nil }

func (p *scopeProvider) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	if tc.FunctionCall == nil {
		return "unused", nil
	}
	scope, ok := requeststate.ToolScopeFromContext(ctx)
	p.mu.Lock()
	p.seen = append(p.seen, scopeObservation{name: tc.FunctionCall.Name, scope: scope, ok: ok})
	p.mu.Unlock()
	return "unused", nil
}

func (p *scopeProvider) observed(name string) (scopeObservation, bool) {
	p.mu.Lock()
	defer p.mu.Unlock()
	for _, obs := range p.seen {
		if obs.name == name {
			return obs, true
		}
	}
	return scopeObservation{}, false
}

// runScopeProbe spawns the query agent with one scripted probe tool call and
// returns the scope that dispatched call observed.
func runScopeProbe(t *testing.T, ctx context.Context, toolName string) scopeObservation {
	t.Helper()
	model := &scriptedLLM{responses: []*llms.ContentResponse{
		toolCallRound(probeCall(toolName)),
		textRound("answer"),
	}}
	prov := &scopeProvider{}
	_, err := spawnQueryAgent(ctx, model, llms.ThinkingModeLow, 0, prov, int64(4213), "system", "user")
	require.NoError(t, err)
	obs, found := prov.observed(toolName)
	require.True(t, found, fmt.Sprintf("the %s call must have been dispatched", toolName))
	return obs
}

// TestSpawnQueryAgent_BindsWikiScopeOverUnmarkedParent pins the spawn
// boundary for a caller that carries no scope marker: the child's dispatches
// must observe the wiki scope, never the permissive unmarked fallback.
func TestSpawnQueryAgent_BindsWikiScopeOverUnmarkedParent(t *testing.T) {
	obs := runScopeProbe(t, t.Context(), "scope_probe")

	assert.Equal(t, requeststate.ScopeWiki, obs.scope)
	assert.True(t, obs.ok, "the child must carry an explicit wiki marker, not the unmarked fallback")
}

// TestSpawnQueryAgent_BindsWikiScopeOverMarkedParent pins the overwrite: a
// parent bound to any other surface still yields a child that observes the
// wiki scope, because the wiki run is its own execution surface.
func TestSpawnQueryAgent_BindsWikiScopeOverMarkedParent(t *testing.T) {
	for name, parent := range map[string]requeststate.ToolScope{
		"main":          requeststate.ScopeMain,
		"subagent leaf": requeststate.ScopeSubagentLeaf,
		"orchestrator":  requeststate.ScopeOrchestrator,
	} {
		t.Run(name, func(t *testing.T) {
			ctx := requeststate.WithToolScope(t.Context(), parent)

			obs := runScopeProbe(t, ctx, "scope_probe")

			assert.Equal(t, requeststate.ScopeWiki, obs.scope)
			assert.True(t, obs.ok, "the wiki binding must overwrite the parent's marker")
		})
	}
}
