package delegatetask_test

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type fixtureRegistryNames map[string]bool

func (r fixtureRegistryNames) Resolve(name string) bool { return r[name] }

func scriptedToolRound(t *testing.T, calls ...llms.ToolCall) string {
	t.Helper()
	type wireCall struct {
		ID       string `json:"id"`
		Type     string `json:"type"`
		Function struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
	}
	wire := make([]wireCall, 0, len(calls))
	for _, call := range calls {
		require.NotNil(t, call.FunctionCall)
		mapped := wireCall{ID: call.ID, Type: call.Type}
		mapped.Function.Name = call.FunctionCall.Name
		mapped.Function.Arguments = call.FunctionCall.Arguments
		wire = append(wire, mapped)
	}
	data, err := json.Marshal(wire)
	require.NoError(t, err)
	return fmt.Sprintf(`{"choices":[{"index":0,"message":{"role":"assistant","tool_calls":%s},"finish_reason":"tool_calls"}],"usage":{"total_tokens":25}}`, data)
}

func namedWiringCall(id, name, input string) llms.ToolCall {
	return llms.ToolCall{
		ID: id, Type: "function",
		FunctionCall: &llms.FunctionCall{Name: name, Arguments: input},
	}
}

func TestNestedDelegationPreservesAuthorityAndDepth(t *testing.T) {
	wiringSetupConfig(t)
	config.GetConfig().DelegateTask.MaxDepth = 2
	const forbidden = "mcp_fixture_forbidden"

	for _, tc := range []struct {
		name      string
		live      bool
		grandFork bool
	}{
		{name: "fork then isolated", live: true},
		{name: "fallback then fork", grandFork: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			provider := newCatalogExecutor(t, wiringRepository{}, "read_fixture", "mcp_fixture_allowed")
			var forbiddenCalls atomic.Int64
			require.NoError(t, provider.RegisterTool(&catalogTool{name: forbidden, call: func(context.Context, string) (string, error) {
				forbiddenCalls.Add(1)
				return "forbidden target executed", nil
			}}))

			searchConfig := config.ToolSearchConfig{Enabled: true}
			candidates := toolsearch.DeriveCandidates(provider, searchConfig)
			broad := toolsearch.Finalize(searchConfig, candidates, toolsearch.ResolvedSummaries{}, nil)
			require.True(t, broad.IsDeferred(forbidden))
			toolsearch.SetActive(broad)
			grantedCandidates := slices.DeleteFunc(slices.Clone(candidates), func(candidate toolsearch.CandidateMeta) bool {
				return candidate.Name == forbidden
			})
			granted := toolsearch.Finalize(searchConfig, grantedCandidates, toolsearch.ResolvedSummaries{}, nil)
			require.True(t, granted.IsDeferred("mcp_fixture_allowed"))
			require.False(t, granted.IsDeferred(forbidden))
			bridge := toolsearch.NewCallTool(granted, provider, fixtureRegistryNames{forbidden: true, "mcp_fixture_allowed": true})
			search := toolsearch.NewSearchTool(granted, nil, searchConfig, granted.EffectiveResultBudget())
			require.NoError(t, provider.RegisterTool(&catalogTool{name: bridge.Name(), call: bridge.Call}))
			require.NoError(t, provider.RegisterTool(&catalogTool{name: search.Name(), call: search.Call}))

			const first = "first child task"
			const second = "second child task"
			rootCall := wiringDelegateToolCall("root-spawn", fmt.Sprintf(`{"prompt":%q,"fork_context":true}`, first))
			secondCall := wiringDelegateToolCall("second-spawn", fmt.Sprintf(`{"prompt":%q,"fork_context":%t}`, second, tc.grandFork))
			rootRound := scriptedToolRound(t, rootCall)
			replies := []string{
				scriptedToolRound(t, namedWiringCall("prior-read", "read_fixture", "{}")),
				scriptedToolRound(t, secondCall),
				scriptedToolRound(t,
					namedWiringCall("denied-direct", forbidden, "{}"),
					namedWiringCall("denied-bridge", "call_tool", fmt.Sprintf(`{"name":%q,"arguments_json":"{}"}`, forbidden)),
					namedWiringCall("denied-search", "search_tools", fmt.Sprintf(`{"query":%q,"limit":1}`, forbidden)),
					namedWiringCall("allowed-bridge", "call_tool", `{"name":"mcp_fixture_allowed","arguments_json":"{}"}`),
					wiringDelegateToolCall("denied-depth", `{"prompt":"a third child must never start"}`)),
				fmt.Sprintf(wiringPlainBody, 100),
				fmt.Sprintf(wiringPlainBody, 100),
			}
			if tc.live {
				replies = append([]string{rootRound}, replies...)
				replies = append(replies, fmt.Sprintf(wiringPlainBody, 100))
			}
			capture := newWiringLeafServer(t, tc.name, 200000, replies...)
			backend := wiringBackend(t, tc.name)
			schemas := []llms.Tool{
				search.GetOpenAISchema(),
				delegatetask.NewDelegateTaskTool(provider).GetOpenAISchema(),
				bridge.GetOpenAISchema(),
				(&catalogTool{name: "read_fixture"}).GetOpenAISchema(),
			}
			parent := delegatetask.Parent{
				Tools: schemas, Backend: backend, Sampling: backend.GetScaledParameters(0), ReplayReasoning: true,
			}
			executor := delegatetask.NewExecutionExecutor(parent, provider)
			ctx, cancel := context.WithTimeout(wiringLeafCtx(), 10*time.Second)
			defer cancel()
			pool := agentpool.GetManager().Pool()
			before := pool.Stats().SubmittedTasks
			const rootMarker = "unsaved live root message"
			if tc.live {
				history := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, rootMarker)}
				agent := lightweight.New(backend.GetLLM(), executor)
				_, err := agent.Execute(ctx, &history, llms.WithTools(schemas))
				require.NoError(t, err)
			} else {
				_, err := executor.ProcessToolCall(ctx, rootCall)
				require.NoError(t, err)
			}
			assert.Equal(t, before+2, pool.Stats().SubmittedTasks)
			assert.Zero(t, forbiddenCalls.Load())
			bodies := capture()
			if tc.live {
				require.Len(t, bodies, 7)
				root, child := decodeWire(t, bodies[0]), decodeWire(t, bodies[1])
				require.Len(t, child, len(root)+1)
				assert.Equal(t, root, child[:len(root)])
				assert.Equal(t, first, child[len(root)].Content)
				assert.NotContains(t, bodies[1], "root-spawn")
				bodies = bodies[1:]
			} else {
				require.Len(t, bodies, 5)
			}
			assert.Contains(t, bodies[0], first)
			assert.Contains(t, bodies[1], "prior-read")
			assert.Contains(t, bodies[2], second)
			assert.NotContains(t, bodies[2], "second-spawn")
			if tc.grandFork {
				assert.Contains(t, bodies[2], first)
				assert.Contains(t, bodies[2], "prior-read")
			} else {
				assert.NotContains(t, bodies[2], first)
				assert.NotContains(t, bodies[2], "prior-read")
				assert.NotContains(t, bodies[2], rootMarker)
			}
			var continuation wiringMessages
			require.NoError(t, json.Unmarshal([]byte(bodies[3]), &continuation))
			results := make(map[string]string)
			for _, m := range continuation.Messages {
				if m.Role == "tool" {
					results[m.ToolCallID] = m.Content
				}
			}
			assert.Contains(t, results["denied-direct"], "unavailable")
			assert.Contains(t, results["denied-bridge"], "NOT_DEFERRED")
			assert.NotContains(t, results["denied-search"], forbidden)
			assert.Contains(t, results["allowed-bridge"], `"ok":true`)
			assert.True(t, strings.Contains(results["denied-depth"], "delegate_task") || strings.Contains(results["denied-depth"], "depth"))
		})
	}
}
