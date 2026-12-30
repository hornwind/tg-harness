package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/agents/aletheia"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/orchestrator"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

var shellActorToolNames = []string{"execute_command", "shell_info"}

func newShellActorTestExecutor(t *testing.T) (*ToolExecutor, map[string]LangChainTool, string) {
	t.Helper()
	clearShellRegistrations(t)
	isolateBotIDProvider(t)

	workingDir := t.TempDir()
	raw := config.DefaultShellConfig()
	raw.Enabled = true
	raw.Shell = "sh"
	raw.Timeout = "10s"
	raw.MaxOutputBytes = 4096
	raw.Environments = map[string]config.ShellEnvironmentConfig{
		"host": {
			Runtime: "host",
			Host:    config.ShellHostConfig{WorkingDir: workingDir},
		},
	}
	setShellRegistrationConfig(t, &config.Config{Shell: raw})

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	adapters := make(map[string]LangChainTool, len(shellActorToolNames))
	for _, name := range shellActorToolNames {
		require.Contains(t, executor.ListTools(), name,
			"enabled host shell configuration must register %s", name)
		tool, getErr := executor.GetTool(name)
		require.NoError(t, getErr)
		adapters[name] = tool
	}
	return executor, adapters, workingDir
}

type shellActorCallPath struct {
	name string
	call func(t *testing.T, ctx context.Context, toolName, input string) (string, error)
}

func newShellActorCallPaths(executor *ToolExecutor, adapters map[string]LangChainTool) []shellActorCallPath {
	return []shellActorCallPath{
		{
			name: "direct Call",
			call: func(t *testing.T, ctx context.Context, toolName, input string) (string, error) {
				t.Helper()
				return adapters[toolName].Call(ctx, input)
			},
		},
		{
			name: "ProcessToolCall",
			call: func(t *testing.T, ctx context.Context, toolName, input string) (string, error) {
				t.Helper()
				result, err := executor.ProcessToolCall(ctx, llms.ToolCall{
					ID:   fmt.Sprintf("shell-actor-%s", toolName),
					Type: "function",
					FunctionCall: &llms.FunctionCall{
						Name:      toolName,
						Arguments: input,
					},
				})
				if err != nil {
					return "", err
				}
				data, marshalErr := json.Marshal(result)
				if marshalErr != nil {
					return "", marshalErr
				}
				return string(data), nil
			},
		},
	}
}

func shellActorTouchInput(t *testing.T, marker string) string {
	t.Helper()
	data, err := json.Marshal(map[string]string{
		"command": fmt.Sprintf("touch %q", marker),
	})
	require.NoError(t, err)
	return string(data)
}

// TestShellActorSurfacesAuthorizationMatrix covers both native shell adapters
// through direct Call and executor ProcessToolCall dispatch for every actor
// scope: allowed scopes reach inspection/validation, and denied scopes return
// an authorization error before argument validation or any host side effect.
func TestShellActorSurfacesAuthorizationMatrix(t *testing.T) {
	executor, adapters, workingDir := newShellActorTestExecutor(t)
	paths := newShellActorCallPaths(executor, adapters)

	scopes := []struct {
		name    string
		ctx     func(*testing.T) context.Context
		allowed bool
	}{
		{
			name:    "missing marker",
			ctx:     func(t *testing.T) context.Context { return t.Context() },
			allowed: true,
		},
		{
			name: "ScopeMain",
			ctx: func(t *testing.T) context.Context {
				return requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)
			},
			allowed: true,
		},
		{
			name: "ScopeSubagentLeaf",
			ctx: func(t *testing.T) context.Context {
				return requeststate.WithToolScope(t.Context(), requeststate.ScopeSubagentLeaf)
			},
			allowed: true,
		},
		{
			name: "ScopeOrchestrator",
			ctx: func(t *testing.T) context.Context {
				return requeststate.WithToolScope(t.Context(), requeststate.ScopeOrchestrator)
			},
			allowed: true,
		},
		{
			name: "ScopeCron",
			ctx: func(t *testing.T) context.Context {
				return requeststate.WithToolScope(t.Context(), requeststate.ScopeCron)
			},
			allowed: true,
		},
		{
			name: "ScopeWiki",
			ctx: func(t *testing.T) context.Context {
				return requeststate.WithToolScope(t.Context(), requeststate.ScopeWiki)
			},
		},
		{
			name: "ScopeDreaming",
			ctx: func(t *testing.T) context.Context {
				return requeststate.WithToolScope(t.Context(), requeststate.ScopeDreaming)
			},
		},
		{
			name: "ScopeSummarization",
			ctx: func(t *testing.T) context.Context {
				return requeststate.WithToolScope(t.Context(), requeststate.ScopeSummarization)
			},
		},
		{
			name: "unknown scope",
			ctx: func(t *testing.T) context.Context {
				return requeststate.WithToolScope(t.Context(), requeststate.ToolScope(999))
			},
		},
	}

	for _, scope := range scopes {
		t.Run(scope.name, func(t *testing.T) {
			for _, path := range paths {
				t.Run(path.name, func(t *testing.T) {
					ctx := scope.ctx(t)
					if scope.allowed {
						out, err := path.call(t, ctx, "shell_info", "{}")
						require.NoError(t, err)
						var overview map[string]any
						require.NoError(t, json.Unmarshal([]byte(out), &overview))
						assert.Equal(t, "host", overview["default_environment"])
						environments, ok := overview["environments"].(map[string]any)
						require.True(t, ok)
						hostSummary, ok := environments["host"].(map[string]any)
						require.True(t, ok)
						assert.Equal(t, "host", hostSummary["runtime"])
						assert.Equal(t, "sh", hostSummary["shell"])
						assert.Equal(t, workingDir, hostSummary["working_dir"])

						out, err = path.call(t, ctx, "shell_info", `{"environment":"default"}`)
						require.NoError(t, err)
						var info map[string]any
						require.NoError(t, json.Unmarshal([]byte(out), &info))
						assert.Equal(t, "host", info["environment"])
						assert.Equal(t, "host", info["runtime"])
						assert.Equal(t, "sh", info["shell"])
						assert.Equal(t, workingDir, info["working_dir"])

						_, err = path.call(t, ctx, "execute_command", "{not-json")
						require.Error(t, err)
						assert.NotContains(t, err.Error(), "not available on this execution surface")
						assert.Contains(t, err.Error(), "execute_command")
						assert.Contains(t, err.Error(), "JSON")
						return
					}

					deniedInputs := []struct {
						label          string
						tool           string
						input          string
						forbidContains string
					}{
						{
							label:          "execute_command malformed JSON",
							tool:           "execute_command",
							input:          "{not-json",
							forbidContains: "JSON",
						},
						{
							label:          "shell_info extra args",
							tool:           "shell_info",
							input:          `{"extra":1}`,
							forbidContains: "only environment is allowed",
						},
						{
							label:          "shell_info valid object",
							tool:           "shell_info",
							input:          "{}",
							forbidContains: "default_environment",
						},
					}
					for _, denied := range deniedInputs {
						t.Run(denied.label, func(t *testing.T) {
							out, err := path.call(t, ctx, denied.tool, denied.input)
							require.Error(t, err)
							assert.Contains(t, err.Error(), denied.tool)
							assert.Contains(t, err.Error(), "not available on this execution surface")
							assert.NotContains(t, err.Error(), denied.forbidContains,
								"authorization must run before validation or inspection")
							assert.NotContains(t, err.Error(), "10s")
							assert.NotContains(t, err.Error(), "4096")
							assert.Empty(t, out)
						})
					}

					marker := filepath.Join(t.TempDir(), "must-not-exist")
					out, err := path.call(t, ctx, "execute_command", shellActorTouchInput(t, marker))
					require.Error(t, err)
					assert.Contains(t, err.Error(), "execute_command")
					assert.Contains(t, err.Error(), "not available on this execution surface")
					assert.Empty(t, out)
					_, statErr := os.Stat(marker)
					assert.True(t, os.IsNotExist(statErr),
						"a denied execute_command must not run the host command")
				})
			}
		})
	}
}

// TestShellActorSurfacesKeepAccess pins the allowed actor surfaces, the
// appended summarization scope identity, and scope-exclusion behavior for the
// native shell tools.
func TestShellActorSurfacesKeepAccess(t *testing.T) {
	executor, adapters, _ := newShellActorTestExecutor(t)

	assert.Equal(t, requeststate.ToolScope(0), requeststate.ScopeMain)
	assert.Equal(t, requeststate.ToolScope(1), requeststate.ScopeSubagentLeaf)
	assert.Equal(t, requeststate.ToolScope(2), requeststate.ScopeOrchestrator)
	assert.Equal(t, requeststate.ToolScope(3), requeststate.ScopeCron)
	assert.Equal(t, requeststate.ToolScope(4), requeststate.ScopeWiki)
	assert.Equal(t, requeststate.ToolScope(5), requeststate.ScopeDreaming)
	assert.Equal(t, requeststate.ToolScope(6), requeststate.ScopeSummarization)
	assert.Equal(t, requeststate.ScopeDreaming+1, requeststate.ScopeSummarization)

	assert.NotContains(t, lightweight.SubagentExcludedTools, "execute_command")
	assert.NotContains(t, lightweight.SubagentExcludedTools, "shell_info")
	assert.NotContains(t, orchestrator.ExcludedTools(), "execute_command")
	assert.NotContains(t, orchestrator.ExcludedTools(), "shell_info")

	assert.Equal(t, []string{"execute_command", "shell_info"},
		toolsearch.ScopeExclusions(requeststate.ScopeSummarization, nil))
	wikiExcluded := toolsearch.ScopeExclusions(requeststate.ScopeWiki, nil)
	assert.Contains(t, wikiExcluded, "execute_command")
	assert.Contains(t, wikiExcluded, "shell_info")

	for _, scope := range []requeststate.ToolScope{
		requeststate.ScopeSubagentLeaf,
		requeststate.ScopeCron,
		requeststate.ScopeOrchestrator,
	} {
		excluded := toolsearch.ScopeExclusions(scope, orchestrator.ExcludedTools())
		assert.NotContains(t, excluded, "execute_command", "scope %d must keep shell access", scope)
		assert.NotContains(t, excluded, "shell_info", "scope %d must keep shell access", scope)
	}

	aletheiaTools := executor.aletheiaTools()
	aletheiaNames := make([]string, 0, len(aletheiaTools))
	for _, tool := range aletheiaTools {
		aletheiaNames = append(aletheiaNames, tool.Name())
	}
	assert.Contains(t, aletheiaNames, "execute_command")
	assert.Contains(t, aletheiaNames, "shell_info")

	leafCtx := requeststate.WithToolScope(t.Context(), requeststate.ScopeSubagentLeaf)
	adapter := aletheia.NewToolExecutorAdapter(aletheiaTools)
	result, err := adapter.ProcessToolCall(leafCtx, llms.ToolCall{
		ID:   "aletheia-shell-info",
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      "shell_info",
			Arguments: `{"environment":"default"}`,
		},
	})
	require.NoError(t, err)
	text, ok := result.(string)
	require.True(t, ok, "the Aletheia adapter returns the raw tool result string")
	var info map[string]any
	require.NoError(t, json.Unmarshal([]byte(text), &info))
	assert.Equal(t, "host", info["runtime"])

	out, err := adapters["shell_info"].Call(leafCtx, `{"environment":"default"}`)
	require.NoError(t, err)
	var directInfo map[string]any
	require.NoError(t, json.Unmarshal([]byte(out), &directInfo))
	assert.Equal(t, "host", directInfo["runtime"])
}
