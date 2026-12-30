package shell

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/filesystem"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zaptest/observer"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

type serviceTestRuntime struct {
	mu       sync.Mutex
	requests []Request
	result   Result
	err      error
}

func (f *serviceTestRuntime) Execute(_ context.Context, req Request) (Result, error) {
	f.mu.Lock()
	f.requests = append(f.requests, req)
	f.mu.Unlock()
	if f.err != nil {
		return Result{}, f.err
	}
	return f.result, nil
}

func (f *serviceTestRuntime) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.requests)
}

func (f *serviceTestRuntime) lastRequest(t *testing.T) Request {
	t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	require.NotEmpty(t, f.requests, "fake runtime was not called")
	return f.requests[len(f.requests)-1]
}

type serviceTestCRI struct {
	runtime       serviceTestRuntime
	startupCalls  atomic.Int64
	startupErr    error
	discoverCalls atomic.Int64
	discovery     criDiscovery
	closeCalls    atomic.Int64
	closeErr      error
}

func (f *serviceTestCRI) Execute(ctx context.Context, req Request) (Result, error) {
	return f.runtime.Execute(ctx, req)
}

func (f *serviceTestCRI) StartupEnsure(_ context.Context) error {
	f.startupCalls.Add(1)
	return f.startupErr
}

func (f *serviceTestCRI) Discover(_ context.Context) criDiscovery {
	f.discoverCalls.Add(1)
	return f.discovery
}

func (f *serviceTestCRI) Close() error {
	f.closeCalls.Add(1)
	return f.closeErr
}

func serviceTestService(
	effective config.ShellEffective,
	runtime runtimeExecutor,
	cri criRuntime,
	filesystemService *filesystem.Service,
) *Service {
	name := effective.Name
	if name == "" {
		name = "default"
	}
	executor := runtime
	if effective.Runtime == shellRuntimeCRI && cri != nil {
		executor = cri
	}
	if executor == nil && cri != nil {
		executor = cri
	}
	snapshot := shellTestSnapshot(effective)
	return &Service{
		snapshot:   snapshot,
		runtimes:   map[string]runtimeExecutor{name: executor},
		authorizer: actorScopeAuthorizer{},
		filesystem: filesystemService,
	}
}

func shellTestSnapshot(effective config.ShellEffective) config.ShellSnapshot {
	name := effective.Name
	if name == "" {
		name = "default"
	}
	snapshot := config.ShellSnapshot{
		DefaultEnvironment: name,
		Environments:       map[string]config.ShellEffective{name: effective},
	}
	if effective.Runtime == shellRuntimeCRI {
		snapshot.CRI = &config.ShellGlobalCRI{
			RuntimeEndpoint: effective.CRI.RuntimeEndpoint,
			InstanceName:    effective.CRI.InstanceName,
			EmptyDirRoot:    effective.CRI.EmptyDirRoot,
		}
	}
	return snapshot
}

func serviceTestHostEffective(t *testing.T, mutate func(*config.ShellEffective)) config.ShellEffective {
	t.Helper()
	raw := config.DefaultShellConfig()
	raw.Enabled = true
	snapshot, err := raw.Effective()
	require.NoError(t, err)
	effective := snapshot.Environments[snapshot.DefaultEnvironment]
	if mutate != nil {
		mutate(&effective)
	}
	return effective
}

func serviceTestCRIEffective(t *testing.T, mutate func(*config.ShellEffective)) config.ShellEffective {
	t.Helper()
	effective := criLifecycleTestEffective(t, mutate)
	effective.Runtime = "cri"
	return effective
}

func TestAuthorizationMatrixAllowsAndDeniesScopes(t *testing.T) {
	scopes := []struct {
		name    string
		ctx     func(*testing.T) context.Context
		allowed bool
	}{
		{
			name:    "missing marker defaults to main",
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
			allowed: false,
		},
		{
			name: "ScopeDreaming",
			ctx: func(t *testing.T) context.Context {
				return requeststate.WithToolScope(t.Context(), requeststate.ScopeDreaming)
			},
			allowed: false,
		},
		{
			name: "unknown numeric scope",
			ctx: func(t *testing.T) context.Context {
				return requeststate.WithToolScope(t.Context(), requeststate.ToolScope(999))
			},
			allowed: false,
		},
		{
			name: "future appended numeric scope",
			ctx: func(t *testing.T) context.Context {
				return requeststate.WithToolScope(t.Context(), requeststate.ScopeDreaming+1)
			},
			allowed: false,
		},
	}

	for _, tc := range scopes {
		t.Run(tc.name, func(t *testing.T) {
			executeEffective := serviceTestHostEffective(t, nil)
			executeRuntime := &serviceTestRuntime{
				result: CompletedResult(0, "ok", "", 0, false, ""),
			}
			executeService := serviceTestService(executeEffective, executeRuntime, nil, nil)
			output, err := executeService.ExecuteCommand(tc.ctx(t), `{"command":"echo hi"}`)
			if tc.allowed {
				require.NoError(t, err)
				assert.NotEmpty(t, output)
				assert.Equal(t, 1, executeRuntime.callCount())
			} else {
				require.Error(t, err)
				assert.Contains(t, err.Error(), "execute_command")
				assert.Contains(t, err.Error(), "not available on this execution surface")
				assert.NotContains(t, err.Error(), "60s")
				assert.NotContains(t, err.Error(), "32768")
				assert.Equal(t, 0, executeRuntime.callCount())

				_, invalidErr := executeService.ExecuteCommand(tc.ctx(t), "{not-json")
				require.Error(t, invalidErr)
				assert.Contains(t, invalidErr.Error(), "not available on this execution surface")
				assert.NotContains(t, invalidErr.Error(), "JSON")
				assert.Equal(t, 0, executeRuntime.callCount())
			}

			infoEffective := serviceTestCRIEffective(t, nil)
			infoCRI := &serviceTestCRI{
				discovery: criDiscovery{Status: criStatusRunning},
			}
			infoService := serviceTestService(
				infoEffective,
				&serviceTestRuntime{},
				infoCRI,
				nil,
			)
			infoOutput, err := infoService.ShellInfo(tc.ctx(t), `{"environment":"default"}`)
			if tc.allowed {
				require.NoError(t, err)
				assert.Contains(t, infoOutput, `"container_status":"running"`)
				assert.Equal(t, int64(1), infoCRI.discoverCalls.Load())
			} else {
				require.Error(t, err)
				assert.Contains(t, err.Error(), "shell_info")
				assert.Contains(t, err.Error(), "not available on this execution surface")
				assert.Equal(t, int64(0), infoCRI.discoverCalls.Load())

				_, extraErr := infoService.ShellInfo(tc.ctx(t), `{"extra":1}`)
				require.Error(t, extraErr)
				assert.Contains(t, extraErr.Error(), "not available on this execution surface")
				assert.NotContains(t, extraErr.Error(), "only environment is allowed")
				assert.Equal(t, int64(0), infoCRI.discoverCalls.Load())
			}
		})
	}
}

type serviceTestAuthorizer struct {
	err   error
	calls int
	tool  string
}

func (a *serviceTestAuthorizer) Authorize(_ context.Context, tool string) error {
	a.calls++
	a.tool = tool
	return a.err
}

func TestShellServiceAuthorizerSeamRunsBeforeValidation(t *testing.T) {
	authorizer := &serviceTestAuthorizer{err: errors.New("custom surface denial")}
	runtime := &serviceTestRuntime{}
	service := serviceTestService(serviceTestHostEffective(t, nil), runtime, nil, nil)
	service.authorizer = authorizer

	_, err := service.ExecuteCommand(t.Context(), "{not-json")
	require.ErrorIs(t, err, authorizer.err)
	assert.Equal(t, 1, authorizer.calls)
	assert.Equal(t, "execute_command", authorizer.tool)
	assert.Equal(t, 0, runtime.callCount())

	_, err = service.ShellInfo(t.Context(), "{not-json")
	require.ErrorIs(t, err, authorizer.err)
	assert.Equal(t, 2, authorizer.calls)
	assert.Equal(t, "shell_info", authorizer.tool)
}

func TestShellServiceExecuteCommandOrchestration(t *testing.T) {
	effective := serviceTestHostEffective(t, func(effective *config.ShellEffective) {
		effective.Shell = "sh"
		effective.Timeout = 45 * time.Second
		effective.TimeoutText = "45s"
	})
	ctx := t.Context()

	invalidInputs := map[string]string{
		"empty":               "",
		"malformed json":      "{not-json",
		"array":               "[]",
		"missing command":     "{}",
		"blank command":       `{"command":"   "}`,
		"trailing background": `{"command":"sleep 5 &"}`,
		"oversized timeout":   `{"command":"echo hi","timeout":"46s"}`,
		"zero timeout":        `{"command":"echo hi","timeout":"0s"}`,
		"timeout background":  `{"command":"echo hi","timeout":"5s","background":true}`,
		"blank directory":     `{"command":"echo hi","directory":""}`,
		"unknown field":       `{"command":"echo hi","extra":true}`,
		"wrong background":    `{"command":"echo hi","background":"yes"}`,
		"unknown environment": `{"command":"echo hi","environment":"missing"}`,
		"wrong environment":   `{"command":"echo hi","environment":7}`,
	}
	for name, input := range invalidInputs {
		t.Run(name, func(t *testing.T) {
			runtime := &serviceTestRuntime{}
			service := serviceTestService(effective, runtime, nil, nil)
			_, err := service.ExecuteCommand(ctx, input)
			require.Error(t, err)
			assert.NotEmpty(t, err.Error())
			assert.Equal(t, 0, runtime.callCount(), "validation rejection must not dispatch")
		})
	}

	for _, tc := range []struct {
		name           string
		input          string
		wantCommand    string
		wantDirectory  string
		wantBackground bool
		wantTimeout    time.Duration
	}{
		{
			name:        "foreground defaults",
			input:       `{"command":"echo hi"}`,
			wantCommand: "echo hi",
			wantTimeout: 45 * time.Second,
		},
		{
			name:          "directory and shorter timeout",
			input:         `{"command":"pwd","directory":"sub","timeout":"5s"}`,
			wantCommand:   "pwd",
			wantDirectory: "sub",
			wantTimeout:   5 * time.Second,
		},
		{
			name:        "equal timeout foreground",
			input:       `{"command":"echo hi","timeout":"45s"}`,
			wantCommand: "echo hi",
			wantTimeout: 45 * time.Second,
		},
		{
			name:           "background has no timeout",
			input:          `{"command":"sleep 1","background":true}`,
			wantCommand:    "sleep 1",
			wantBackground: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			runtime := &serviceTestRuntime{
				result: CompletedResult(0, "ok", "", 0, false, ""),
			}
			service := serviceTestService(effective, runtime, nil, nil)
			_, err := service.ExecuteCommand(ctx, tc.input)
			require.NoError(t, err)
			req := runtime.lastRequest(t)
			assert.Equal(t, tc.wantCommand, req.Command)
			assert.Equal(t, effective.Shell, req.Shell)
			assert.Equal(t, tc.wantDirectory, req.WorkingDir)
			assert.Equal(t, tc.wantBackground, req.Background)
			assert.Equal(t, tc.wantTimeout, req.Timeout)
		})
	}

	t.Run("runtime error is returned wrapped with the selected environment", func(t *testing.T) {
		runtimeErr := errors.New("execute_command host launch stage failed: sentinel")
		runtime := &serviceTestRuntime{err: runtimeErr}
		service := serviceTestService(effective, runtime, nil, nil)
		_, err := service.ExecuteCommand(ctx, `{"command":"echo hi"}`)
		require.ErrorIs(t, err, runtimeErr)
		assert.Equal(t, fmt.Sprintf("environment %q: %s", effective.Name, runtimeErr), err.Error())
		assert.Equal(t, 1, runtime.callCount())
	})

	t.Run("result JSON returned as string", func(t *testing.T) {
		result := CompletedResult(7, "out", "err", 1250*time.Millisecond, true, "")
		expected, err := result.environmentJSON(effective.Name)
		require.NoError(t, err)
		runtime := &serviceTestRuntime{result: result}
		service := serviceTestService(effective, runtime, nil, nil)
		output, err := service.ExecuteCommand(ctx, `{"command":"echo hi"}`)
		require.NoError(t, err)
		assert.Equal(t, expected, output)
	})
}

func TestShellServiceEnvironmentSelectionRoutingAndOverview(t *testing.T) {
	workDir := t.TempDir()
	raw := config.DefaultShellConfig()
	raw.Enabled = true
	raw.DefaultEnvironment = "zinc"
	raw.CRI = &config.ShellGlobalCRIConfig{
		RuntimeEndpoint: "unix:///run/cri-dockerd.sock",
		InstanceName:    "inspection",
	}
	raw.Environments = map[string]config.ShellEnvironmentConfig{
		"zinc": {
			Runtime: "host",
			Host:    config.ShellHostConfig{WorkingDir: workDir},
		},
		"amber": {
			Runtime:        "host",
			Description:    "Limited local shell",
			Shell:          "sh",
			Timeout:        "1s",
			MaxOutputBytes: 4,
			Host:           config.ShellHostConfig{WorkingDir: workDir},
		},
		"development": {
			Runtime:     "cri",
			Description: "Development workspace",
			CRI: config.ShellCRIConfig{
				Image:    "example/development:test",
				Lifetime: "24h",
			},
		},
	}
	snapshot, err := raw.Effective()
	require.NoError(t, err)
	zincRuntime := &serviceTestRuntime{result: CompletedResult(0, "zinc", "", 0, false, "")}
	amberRuntime := &serviceTestRuntime{result: CompletedResult(0, "amber", "", 0, false, "")}
	developmentCRI := &serviceTestCRI{
		discovery: criDiscovery{Status: criStatusRunning},
		runtime: serviceTestRuntime{
			result: CompletedResult(0, "development", "", 0, false, ""),
		},
	}
	service := &Service{
		snapshot: snapshot,
		runtimes: map[string]runtimeExecutor{
			"zinc":        zincRuntime,
			"amber":       amberRuntime,
			"development": developmentCRI,
		},
	}

	overviewJSON := fmt.Sprintf(`{
		"default_environment": "zinc",
		"environments": {
			"amber": {
				"runtime": "host",
				"description": "Limited local shell",
				"shell": "sh",
				"working_dir": %q
			},
			"development": {
				"runtime": "cri",
				"description": "Development workspace",
				"shell": "bash",
				"working_dir": "",
				"image": "example/development:test"
			},
			"zinc": {
				"runtime": "host",
				"shell": "bash",
				"working_dir": %q
			}
		}
	}`, workDir, workDir)
	for _, input := range []string{"{}", `{"environment":""}`} {
		output, err := service.ShellInfo(t.Context(), input)
		require.NoError(t, err)
		require.JSONEq(t, overviewJSON, output)
	}
	assert.Equal(t, 0, zincRuntime.callCount())
	assert.Equal(t, 0, amberRuntime.callCount())
	assert.Zero(t, developmentCRI.discoverCalls.Load())

	zincDetail, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
	require.NoError(t, err)
	require.JSONEq(t, fmt.Sprintf(`{
		"environment": "zinc",
		"runtime": "host",
		"shell": "bash",
		"timeout": "60s",
		"max_output_bytes": 32768,
		"working_dir": %q
	}`, workDir), zincDetail)
	sameZincDetail, err := service.ShellInfo(t.Context(), `{"environment":"zinc"}`)
	require.NoError(t, err)
	assert.Equal(t, zincDetail, sameZincDetail)

	amberDetail, err := service.ShellInfo(t.Context(), `{"environment":"amber"}`)
	require.NoError(t, err)
	require.JSONEq(t, fmt.Sprintf(`{
		"environment": "amber",
		"description": "Limited local shell",
		"runtime": "host",
		"shell": "sh",
		"timeout": "1s",
		"max_output_bytes": 4,
		"working_dir": %q
	}`, workDir), amberDetail)

	developmentDetail, err := service.ShellInfo(t.Context(), `{"environment":"development"}`)
	require.NoError(t, err)
	require.JSONEq(t, `{
		"environment": "development",
		"description": "Development workspace",
		"runtime": "cri",
		"shell": "bash",
		"timeout": "60s",
		"max_output_bytes": 32768,
		"image": "example/development:test",
		"working_dir": "",
		"lifetime": "24h",
		"container_status": "running",
		"recreation_pending": false,
		"mounts": []
	}`, developmentDetail)
	assert.Equal(t, int64(1), developmentCRI.discoverCalls.Load())
	assert.Equal(t, 0, developmentCRI.runtime.callCount())

	const unknown = `Unknown environment "unknown". Available environments: amber, development, zinc. Default: zinc.`
	_, inspectErr := service.ShellInfo(t.Context(), `{"environment":"unknown"}`)
	require.EqualError(t, inspectErr, unknown)
	_, executeErr := service.ExecuteCommand(t.Context(), `{"environment":"unknown","command":"printf unexpected"}`)
	require.EqualError(t, executeErr, unknown)
	for _, invalid := range []string{
		`{"command":"true","environment":"amber","timeout":"2s"}`,
		`{"command":"true","environment":"amber","timeout":"100ms","background":true}`,
		`{"command":"true","environment":"amber","directory":null}`,
	} {
		_, err := service.ExecuteCommand(t.Context(), invalid)
		require.ErrorContains(t, err, `environment "amber"`)
	}
	assert.Equal(t, 0, zincRuntime.callCount())
	assert.Equal(t, 0, amberRuntime.callCount())
	assert.Equal(t, int64(1), developmentCRI.discoverCalls.Load())
	assert.Equal(t, 0, developmentCRI.runtime.callCount())

	for _, tc := range []struct {
		name    string
		input   string
		runtime *serviceTestRuntime
		env     string
	}{
		{name: "omitted environment", input: `{"command":"printf zinc"}`, runtime: zincRuntime, env: "zinc"},
		{name: "empty environment", input: `{"command":"printf zinc","environment":""}`, runtime: zincRuntime, env: "zinc"},
		{name: "default selector", input: `{"command":"printf zinc","environment":"default"}`, runtime: zincRuntime, env: "zinc"},
		{name: "exact default name", input: `{"command":"printf zinc","environment":"zinc"}`, runtime: zincRuntime, env: "zinc"},
		{name: "exact other name", input: `{"command":"printf amber","environment":"amber"}`, runtime: amberRuntime, env: "amber"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			before := tc.runtime.callCount()
			output, err := service.ExecuteCommand(t.Context(), tc.input)
			require.NoError(t, err)
			assert.Contains(t, output, fmt.Sprintf(`"environment":%q`, tc.env))
			assert.Equal(t, before+1, tc.runtime.callCount())
			req := tc.runtime.lastRequest(t)
			if tc.env == "amber" {
				assert.Equal(t, "sh", req.Shell)
				assert.Equal(t, time.Second, req.Timeout)
			} else {
				assert.Equal(t, "bash", req.Shell)
				assert.Equal(t, 60*time.Second, req.Timeout)
			}
		})
	}

	validateTools := NewTools(service)
	require.NoError(t, validateTools[0].ValidateParameters(map[string]any{
		"command": "true", "environment": "amber", "timeout": "1s",
	}))
	validateErr := validateTools[0].ValidateParameters(map[string]any{
		"command": "true", "environment": "amber", "timeout": "2s",
	})
	_, callErr := service.ExecuteCommand(t.Context(), `{"command":"true","environment":"amber","timeout":"2s"}`)
	require.Error(t, validateErr)
	require.Error(t, callErr)
	assert.Equal(t, callErr.Error(), validateErr.Error())
	unknownValidateErr := validateTools[1].ValidateParameters(map[string]any{"environment": "unknown"})
	assert.EqualError(t, unknownValidateErr, unknown)

	service.authorizer = &serviceTestAuthorizer{err: errors.New("denied before selection")}
	_, err = service.ExecuteCommand(t.Context(), `{"command":"true","environment":"unknown"}`)
	require.EqualError(t, err, "denied before selection")
	_, err = service.ShellInfo(t.Context(), `{"environment":"unknown"}`)
	require.EqualError(t, err, "denied before selection")
	assert.Equal(t, 1, amberRuntime.callCount())
}

func serviceTestCRIStreamTool(
	t *testing.T,
	targetURL string,
	mutate func(*config.ShellEffective),
) Tool {
	t.Helper()
	effective := serviceTestCRIEffective(t, mutate)
	client := &criLifecycleTestClient{}
	executor, err := newCRIExecutor(effective, client, "bot-123", criHostPaths(map[string]config.ShellEffective{effective.Name: effective}, effective.CRI.RuntimeEndpoint))
	require.NoError(t, err)
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
	executor.clock = func() time.Time { return now }
	criLifecycleTestWireRunning(client, executor, "bot-123", now.Add(-time.Minute))
	executor.verifiedContainerID = "container-1"
	session := criTestOpenSession(t, targetURL)
	executor.openSession = func(context.Context, criClient, string, []string) (*execSession, error) {
		return session, nil
	}
	service := serviceTestService(effective, executor, executor, nil)
	return NewTools(service)[0]
}

func TestExecuteCommandToolCRIStreamFailureReasons(t *testing.T) {
	endpointSentinel := "cri-endpoint-sentinel"
	sessionTokenSentinel := "session-token-sentinel"
	mutateEndpoint := func(effective *config.ShellEffective) {
		effective.CRI.RuntimeEndpoint = fmt.Sprintf("unix:///tmp/%s.sock", endpointSentinel)
	}

	t.Run("connection refused", func(t *testing.T) {
		listener, err := net.Listen("tcp", "127.0.0.1:0")
		require.NoError(t, err)
		address := listener.Addr().String()
		require.NoError(t, listener.Close())
		rawURL := fmt.Sprintf("http://%s/exec/session?token=%s", address, sessionTokenSentinel)
		tool := serviceTestCRIStreamTool(t, rawURL, mutateEndpoint)
		_, err = tool.Call(t.Context(), `{"command":"echo hi"}`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "connection to the loopback streaming listener was refused")
		assert.Contains(t, err.Error(), "before a switched-protocol upgrade was observed")
		assert.Contains(t, err.Error(), "not confirmed started")
		assert.Contains(t, err.Error(), "not replayed")
		assert.NotContains(t, err.Error(), rawURL)
		assert.NotContains(t, err.Error(), sessionTokenSentinel)
		assert.NotContains(t, err.Error(), endpointSentinel)
		assert.NotContains(t, err.Error(), "http://")
	})

	t.Run("redirect rejected and not followed", func(t *testing.T) {
		var fallbackRequests atomic.Int32
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method != http.MethodPost {
				fallbackRequests.Add(1)
				http.NotFound(w, r)
				return
			}
			w.Header().Set(
				"Location",
				fmt.Sprintf("http://%s/followed?token=%s", r.Host, sessionTokenSentinel),
			)
			w.WriteHeader(http.StatusFound)
		}))
		t.Cleanup(server.Close)
		rawURL := criTestTargetURL(t, server)
		tool := serviceTestCRIStreamTool(t, rawURL, mutateEndpoint)
		_, err := tool.Call(t.Context(), `{"command":"echo hi"}`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "redirected the upgrade request")
		assert.Contains(t, err.Error(), "redirects are rejected and not followed")
		assert.Contains(t, err.Error(), "not confirmed started")
		assert.NotContains(t, err.Error(), rawURL)
		assert.NotContains(t, err.Error(), sessionTokenSentinel)
		assert.NotContains(t, err.Error(), endpointSentinel)
		assert.NotContains(t, err.Error(), "/followed")
		assert.Equal(t, int32(0), fallbackRequests.Load())
	})

	t.Run("rejected SPDY and WebSocket upgrades", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			if r.Method == http.MethodPost {
				http.Error(w, "SPDY rejected", http.StatusBadRequest)
				return
			}
			http.Error(w, "WebSocket rejected", http.StatusForbidden)
		}))
		t.Cleanup(server.Close)
		rawURL := criTestTargetURL(t, server)
		tool := serviceTestCRIStreamTool(t, rawURL, mutateEndpoint)
		_, err := tool.Call(t.Context(), `{"command":"echo hi"}`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "streaming listener rejected the SPDY upgrade")
		assert.Contains(t, err.Error(), "WebSocket fallback also failed")
		assert.Contains(t, err.Error(), "before a switched-protocol upgrade was observed")
		assert.Contains(t, err.Error(), "not confirmed started")
		assert.NotContains(t, err.Error(), rawURL)
		assert.NotContains(t, err.Error(), sessionTokenSentinel)
		assert.NotContains(t, err.Error(), endpointSentinel)
		assert.NotContains(t, err.Error(), "http://")
	})
}

func TestShellServiceRuntimeDispatchHasNoFallback(t *testing.T) {
	t.Run("host service dispatches only to host runtime", func(t *testing.T) {
		hostRuntime := &serviceTestRuntime{
			result: CompletedResult(0, "ok", "", 0, false, ""),
		}
		criSpy := &serviceTestCRI{discovery: criDiscovery{Status: criStatusRunning}}
		effective := serviceTestHostEffective(t, nil)
		service := serviceTestService(effective, hostRuntime, criSpy, nil)

		_, err := service.ExecuteCommand(t.Context(), `{"command":"echo hi"}`)
		require.NoError(t, err)
		_, err = service.ShellInfo(t.Context(), "{}")
		require.NoError(t, err)

		assert.Equal(t, 1, hostRuntime.callCount())
		assert.Equal(t, 0, criSpy.runtime.callCount())
		assert.Zero(t, criSpy.discoverCalls.Load())
	})

	t.Run("cri service dispatches only to cri runtime and does not fall back on error", func(t *testing.T) {
		criRuntimeErr := errors.New("CRI launch stage failed: sentinel")
		criFake := &serviceTestCRI{
			discovery: criDiscovery{Status: criStatusRunning},
		}
		criFake.runtime.result = CompletedResult(0, "ok", "", 0, false, "")
		service := serviceTestService(serviceTestCRIEffective(t, nil), criFake, criFake, nil)

		output, err := service.ExecuteCommand(t.Context(), `{"command":"echo hi"}`)
		require.NoError(t, err)
		assert.NotEmpty(t, output)
		assert.Equal(t, 1, criFake.runtime.callCount())

		criFake.runtime.err = criRuntimeErr
		_, err = service.ExecuteCommand(t.Context(), `{"command":"echo hi"}`)
		require.ErrorIs(t, err, criRuntimeErr)
		assert.Equal(t, 2, criFake.runtime.callCount())
	})
}

func TestShellServiceConcurrentCallsAreStateless(t *testing.T) {
	effective := serviceTestHostEffective(t, nil)
	runtime := &serviceTestRuntime{
		result: CompletedResult(0, "ok", "", 0, false, ""),
	}
	service := serviceTestService(effective, runtime, nil, nil)

	const workers = 16
	var wg sync.WaitGroup
	errs := make(chan error, workers*2)
	for range workers {
		wg.Go(func() {
			if _, err := service.ExecuteCommand(t.Context(), `{"command":"echo hi"}`); err != nil {
				errs <- err
			}
			output, err := service.ShellInfo(t.Context(), "{}")
			if err != nil {
				errs <- err
				return
			}
			if !strings.Contains(output, `"runtime":"host"`) {
				errs <- errors.New("shell_info output lost the host runtime")
			}
		})
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}
	assert.Equal(t, workers, runtime.callCount())
}

func TestShellServiceStartupAndClose(t *testing.T) {
	t.Run("close before startup prevents inventory and prewarm", func(t *testing.T) {
		client := &criLifecycleTestClient{}
		service, err := newService(serviceTestMultiSnapshot(t, nil), client)
		require.NoError(t, err)
		require.NoError(t, service.Close())
		require.ErrorContains(t, service.Startup(t.Context()), "closed")
		assert.Equal(t, []string{"Close"}, client.methodNames())
	})

	t.Run("host startup and close are no-ops", func(t *testing.T) {
		criSpy := &serviceTestCRI{
			startupErr: errors.New("host must not start CRI"),
			closeErr:   errors.New("host must not close CRI"),
		}
		service := serviceTestService(
			serviceTestHostEffective(t, nil),
			&serviceTestRuntime{},
			criSpy,
			nil,
		)
		require.NoError(t, service.Startup(t.Context()))
		require.NoError(t, service.Close())
		assert.Zero(t, criSpy.startupCalls.Load())
		assert.Zero(t, criSpy.closeCalls.Load())
	})

	t.Run("cri startup and close propagate errors and close is idempotent", func(t *testing.T) {
		startupErr := errors.New("CRI inventory stage failed: sentinel")
		closeErr := errors.New("CRI close stage failed: sentinel")
		effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.InstanceName = "instance"
		})
		client := &criLifecycleTestClient{
			listPodSandboxes: func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
				return nil, startupErr
			},
			close: func() error { return closeErr },
		}
		service, err := newService(shellTestSnapshot(effective), client)
		require.NoError(t, err)

		err = service.Startup(t.Context())
		require.ErrorIs(t, err, startupErr)
		assert.Equal(t, 1, client.callCount("ListPodSandboxes"))

		err = service.Close()
		require.ErrorIs(t, err, closeErr)
		assert.Equal(t, 1, client.callCount("Close"))

		err = service.Close()
		require.ErrorIs(t, err, closeErr)
		assert.Equal(t, 1, client.callCount("Close"))
	})

	t.Run("cri startup success prepares CRI and closes once", func(t *testing.T) {
		effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.InstanceName = "instance"
		})
		client := &criLifecycleTestClient{}
		service, err := newService(shellTestSnapshot(effective), client)
		require.NoError(t, err)
		require.NoError(t, service.Startup(t.Context()))
		assert.Equal(t, 1, client.callCount("ListPodSandboxes"))
		require.NoError(t, service.Close())
		assert.Equal(t, 1, client.callCount("Close"))
	})
}
func TestShellServiceMissingIdentityStartupAndInfo(t *testing.T) {
	_ = criLifecycleTestCaptureLogs(t)
	effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
		effective.CRI.InstanceName = ""
	})
	client := &criLifecycleTestClient{}
	executor, err := newCRIExecutor(effective, client, "", criHostPaths(map[string]config.ShellEffective{effective.Name: effective}, effective.CRI.RuntimeEndpoint))
	require.NoError(t, err)
	service := serviceTestService(effective, executor, executor, nil)

	startupErr := service.Startup(t.Context())
	require.Error(t, startupErr)
	assert.Contains(t, startupErr.Error(), "instance identity is unavailable")
	assert.Empty(t, client.callsSnapshot(), "identity failure must not contact CRI")

	output, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
	require.NoError(t, err)
	var document struct {
		ContainerStatus   string `json:"container_status"`
		RecreationPending bool   `json:"recreation_pending"`
	}
	require.NoError(t, json.Unmarshal([]byte(output), &document))
	assert.Equal(t, "unavailable", document.ContainerStatus)
	assert.False(t, document.RecreationPending)
	assert.NotContains(t, output, "bot-0")
	assert.Empty(t, client.callsSnapshot(), "shell_info discovery must stay read-only and contact-free")
}

func TestShellServiceNewServiceConstructsSnapshotsAndRejectsUnknownRuntime(t *testing.T) {
	t.Run("host NewService snapshots effective configuration", func(t *testing.T) {
		effective := serviceTestHostEffective(t, func(effective *config.ShellEffective) {
			effective.Host.InheritEnv = []string{"PATH", "HOME"}
			effective.CRI.Command = []string{"sleep"}
		})
		service, err := NewService(ServiceOptions{Config: shellTestSnapshot(effective), BotID: 0})
		require.NoError(t, err)

		effective.Host.InheritEnv[0] = "MUTATED"
		effective.CRI.Command[0] = "MUTATED"
		stored := service.snapshot.Environments[service.snapshot.DefaultEnvironment]
		assert.Equal(t, "PATH", stored.Host.InheritEnv[0])
		assert.Equal(t, "sleep", stored.CRI.Command[0])
	})

	t.Run("cri NewService uses configured instance name without bot id", func(t *testing.T) {
		effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.RuntimeEndpoint = fmt.Sprintf(
				"unix://%s",
				filepath.Join(t.TempDir(), "missing.sock"),
			)
			effective.CRI.InstanceName = "configured-instance"
		})
		service, err := NewService(ServiceOptions{Config: shellTestSnapshot(effective), BotID: 0})
		require.NoError(t, err)
		t.Cleanup(func() { _ = service.Close() })
		executor, ok := service.runtimes[service.snapshot.DefaultEnvironment].(*criExecutor)
		require.True(t, ok)
		assert.Equal(t, "configured-instance", executor.instanceName)
	})

	t.Run("cri NewService derives bot instance name from bot id", func(t *testing.T) {
		effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.RuntimeEndpoint = fmt.Sprintf(
				"unix://%s",
				filepath.Join(t.TempDir(), "missing.sock"),
			)
			effective.CRI.InstanceName = ""
		})
		service, err := NewService(ServiceOptions{Config: shellTestSnapshot(effective), BotID: 42})
		require.NoError(t, err)
		t.Cleanup(func() { _ = service.Close() })
		executor, ok := service.runtimes[service.snapshot.DefaultEnvironment].(*criExecutor)
		require.True(t, ok)
		assert.Equal(t, "bot-42", executor.instanceName)
	})

	t.Run("cri NewService rejects invalid endpoint", func(t *testing.T) {
		effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.RuntimeEndpoint = "not-a-unix-endpoint"
		})
		_, err := NewService(ServiceOptions{Config: shellTestSnapshot(effective)})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.cri.runtimeEndpoint")
	})

	t.Run("unknown runtime rejected", func(t *testing.T) {
		effective := serviceTestHostEffective(t, func(effective *config.ShellEffective) {
			effective.Runtime = "container"
		})
		_, err := NewService(ServiceOptions{Config: shellTestSnapshot(effective)})
		require.Error(t, err)
		assert.Contains(t, err.Error(), fmt.Sprintf("shell.environments.%s.runtime", effective.Name))
	})
}

func serviceTestMultiSnapshot(t *testing.T, mutate func(*config.ShellConfig)) config.ShellSnapshot {
	t.Helper()
	raw := config.DefaultShellConfig()
	raw.Enabled = true
	raw.DefaultEnvironment = "warm"
	raw.CRI = &config.ShellGlobalCRIConfig{
		RuntimeEndpoint: "unix:///run/cri-dockerd.sock",
		InstanceName:    "workspace",
	}
	raw.Environments = map[string]config.ShellEnvironmentConfig{
		"warm": {
			Runtime: "cri",
			CRI: config.ShellCRIConfig{
				Prewarm:         true,
				Image:           "example/warm:test",
				ImagePullPolicy: "Always",
			},
		},
		"lazy": {
			Runtime: "cri",
			CRI: config.ShellCRIConfig{
				Image:           "example/lazy:test",
				ImagePullPolicy: "Always",
			},
		},
		"local": {Runtime: "host"},
	}
	if mutate != nil {
		mutate(&raw)
	}
	snapshot, err := raw.Effective()
	require.NoError(t, err)
	return snapshot
}

func serviceTestInstallRuntime(service *Service, client *criLifecycleTestClient) *criLifecycleTestStreamRecorder {
	client.runPodSandbox = func(_ context.Context, cfg *runtimeapi.PodSandboxConfig) (string, error) {
		return cfg.GetMetadata().GetName(), nil
	}
	client.createContainer = func(_ context.Context, sandbox string, _ *runtimeapi.ContainerConfig, _ *runtimeapi.PodSandboxConfig) (string, error) {
		return fmt.Sprintf("%s-container", sandbox), nil
	}
	client.listPodSandboxes = func(_ context.Context, selector map[string]string) ([]*runtimeapi.PodSandbox, error) {
		var sandboxes []*runtimeapi.PodSandbox
		for _, call := range client.callsByName("RunPodSandbox") {
			cfg := call.RunSandboxConfig
			if matchesOwnership(cfg.Labels, selector) {
				sandboxes = append(sandboxes, &runtimeapi.PodSandbox{
					Id: cfg.GetMetadata().GetName(), Labels: cfg.Labels, Metadata: cfg.Metadata, Annotations: cfg.Annotations,
				})
			}
		}
		return sandboxes, nil
	}
	client.podSandboxStatus = func(_ context.Context, id string) (*runtimeapi.PodSandboxStatus, error) {
		return &runtimeapi.PodSandboxStatus{Id: id, State: runtimeapi.PodSandboxState_SANDBOX_READY}, nil
	}
	client.listContainers = func(_ context.Context, sandbox string) ([]*runtimeapi.Container, error) {
		var containers []*runtimeapi.Container
		for _, call := range client.callsByName("CreateContainer") {
			if call.SandboxID == sandbox {
				cfg := call.ContainerConfig
				containers = append(containers, &runtimeapi.Container{
					Id: fmt.Sprintf("%s-container", sandbox), PodSandboxId: sandbox, Labels: cfg.Labels, Metadata: cfg.Metadata,
					Annotations: cfg.Annotations,
				})
			}
		}
		return containers, nil
	}
	client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
		for _, call := range client.callsByName("CreateContainer") {
			if id == fmt.Sprintf("%s-container", call.SandboxID) {
				return &runtimeapi.ContainerStatus{
					Id: id, State: runtimeapi.ContainerState_CONTAINER_RUNNING, StartedAt: time.Now().UnixNano(),
					Labels: call.ContainerConfig.Labels, Annotations: call.ContainerConfig.Annotations,
				}, nil
			}
		}
		return nil, fmt.Errorf("unexpected container ID %q", id)
	}
	recorder := newCRILifecycleTestStreamRecorder()
	for _, executor := range service.runtimes {
		if cri, ok := executor.(*criExecutor); ok {
			recorder.install(cri)
		}
	}
	return recorder
}

func TestShellServicePerEnvironmentConstructionAndSharedClient(t *testing.T) {
	t.Run("builds one executor per environment with one shared client and protected-path inventory", func(t *testing.T) {
		root := t.TempDir()
		require.NoError(t, os.Chmod(root, 0o700))
		hostData := t.TempDir()
		snapshot := serviceTestMultiSnapshot(t, func(raw *config.ShellConfig) {
			raw.CRI.EmptyDirRoot = root
			raw.Environments["warm"] = config.ShellEnvironmentConfig{
				Runtime: "cri",
				CRI: config.ShellCRIConfig{
					Prewarm:         true,
					Image:           "example/warm:test",
					ImagePullPolicy: "Always",
					SecurityContext: config.ShellSecurityContextConfig{
						SeccompProfile: &config.ShellSeccompProfile{
							Type:             "Localhost",
							LocalhostProfile: "/etc/seccomp/warm.json",
						},
					},
					Volumes: []config.ShellVolume{{
						Name:     "data",
						HostPath: config.ShellHostPath{Path: hostData, Type: "Directory"},
					}},
					VolumeMounts: []config.ShellVolumeMount{{Name: "data", MountPath: "/data"}},
				},
			}
			raw.Environments["lazy"] = config.ShellEnvironmentConfig{
				Runtime: "cri",
				CRI: config.ShellCRIConfig{
					Image:           "example/lazy:test",
					ImagePullPolicy: "Always",
					Volumes:         []config.ShellVolume{{Name: "tmp", EmptyDir: &config.ShellEmptyDir{}}},
					VolumeMounts:    []config.ShellVolumeMount{{Name: "tmp", MountPath: "/tmp"}},
				},
			}
		})
		client := &criLifecycleTestClient{}
		service, err := newService(snapshot, client)
		require.NoError(t, err)
		t.Cleanup(func() { require.NoError(t, service.Close()) })

		require.Len(t, service.runtimes, 3)
		_, hostOK := service.runtimes["local"].(*hostExecutor)
		assert.True(t, hostOK)
		warm, warmOK := service.runtimes["warm"].(*criExecutor)
		lazy, lazyOK := service.runtimes["lazy"].(*criExecutor)
		require.True(t, warmOK)
		require.True(t, lazyOK)
		assert.Same(t, client, warm.client)
		assert.Same(t, client, lazy.client)
		assert.Same(t, client, service.client)
		assert.Equal(t, "workspace", service.snapshot.CRI.InstanceName)
		assert.Equal(t, "workspace", warm.instanceName)
		assert.Equal(t, "workspace", lazy.instanceName)

		configPaths := make([]string, 0, len(service.hostPaths))
		for _, entry := range service.hostPaths {
			configPaths = append(configPaths, entry.configPath)
		}
		assert.Contains(t, configPaths, "shell.environments.warm.cri.volumes[0].hostPath.path")
		assert.Contains(t, configPaths, "shell.environments.warm.cri.securityContext.seccompProfile.localhostProfile")
		assert.Contains(t, configPaths, "shell.cri.runtimeEndpoint")
		endpointCount := 0
		for _, path := range configPaths {
			if path == "shell.cri.runtimeEndpoint" {
				endpointCount++
			}
		}
		assert.Equal(t, 1, endpointCount)
	})

	t.Run("construction failure returns environment-scoped error and closes shared client once", func(t *testing.T) {
		client := &criLifecycleTestClient{}
		snapshot := serviceTestMultiSnapshot(t, func(raw *config.ShellConfig) {
			raw.Environments["lazy"] = config.ShellEnvironmentConfig{
				Runtime: "cri",
				CRI:     config.ShellCRIConfig{Image: ""},
			}
		})
		snapshot.Environments["lazy"] = func() config.ShellEffective {
			env := snapshot.Environments["lazy"]
			env.CRI.Image = ""
			return env
		}()
		service, err := newService(snapshot, client)
		require.Error(t, err)
		assert.Nil(t, service)
		assert.Contains(t, err.Error(), `environment "lazy"`)
		assert.Contains(t, err.Error(), "cri.image")
		assert.Equal(t, 1, client.callCount("Close"))
	})

	t.Run("unsupported runtime returns environment-scoped error and closes shared client once", func(t *testing.T) {
		client := &criLifecycleTestClient{}
		snapshot := serviceTestMultiSnapshot(t, nil)
		snapshot.Environments["lazy"] = func() config.ShellEffective {
			env := snapshot.Environments["lazy"]
			env.Runtime = "container"
			return env
		}()
		scene, err := newService(snapshot, client)
		require.Error(t, err)
		assert.Nil(t, scene)
		assert.Contains(t, err.Error(), `environment "lazy"`)
		assert.Contains(t, err.Error(), "shell.environments.lazy.runtime")
		assert.Equal(t, 1, client.callCount("Close"))
	})
}

func TestShellServiceStartupWarningsPerEnvironment(t *testing.T) {
	logs := criLifecycleTestCaptureLogs(t)
	snapshot := serviceTestMultiSnapshot(t, nil)
	warm := snapshot.Environments["warm"]
	warm.CRI.RunAsUser = nil
	warm.CRI.SeccompProfile = config.ShellSeccompProfile{Type: "Unconfined"}
	snapshot.Environments["warm"] = warm
	lazy := snapshot.Environments["lazy"]
	lazy.CRI.RunAsUser = nil
	lazy.CRI.SeccompProfile = config.ShellSeccompProfile{Type: "RuntimeDefault"}
	snapshot.Environments["lazy"] = lazy
	client := &criLifecycleTestClient{}
	service, err := newService(snapshot, client)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, service.Close()) })
	require.NoError(t, service.Startup(t.Context()))
	require.NoError(t, service.Startup(t.Context()))

	warnings := securityTestStartupWarnings(logs)
	require.Len(t, warnings, 3)
	byEnvironment := make(map[string][]string)
	for _, entry := range warnings {
		fields := entry.ContextMap()
		environment := fmt.Sprint(fields["environment"])
		byEnvironment[environment] = append(byEnvironment[environment], fmt.Sprint(fields["config_path"]))
	}
	assert.Contains(t, byEnvironment["warm"], "shell.environments.warm.cri.securityContext.runAsUser")
	assert.Contains(t, byEnvironment["warm"], "shell.environments.warm.cri.securityContext.seccompProfile.type")
	assert.Contains(t, byEnvironment["lazy"], "shell.environments.lazy.cri.securityContext.runAsUser")
	assert.NotContains(t, byEnvironment["warm"], "shell.environments.lazy.cri.securityContext.runAsUser")
}

func TestShellServiceStartupPreparationFailureLogsAndContinues(t *testing.T) {
	logs := criLifecycleTestCaptureLogs(t)
	snapshot := serviceTestMultiSnapshot(t, func(raw *config.ShellConfig) {
		raw.DefaultEnvironment = "local"
		raw.CRI.InstanceName = "workspace"
		raw.CRI.EmptyDirRoot = "/secret/empty-root"
	})
	require.True(t, snapshot.Environments["warm"].Prewarm)
	secretEndpoint := snapshot.CRI.RuntimeEndpoint
	inventoryErr := errors.New("test runtime unavailable")
	client := &criLifecycleTestClient{}
	client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
		return nil, fmt.Errorf("dial %s failed: %w", secretEndpoint, inventoryErr)
	}
	service, err := newService(snapshot, client)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, service.Close()) })

	startupErr := service.Startup(t.Context())
	require.ErrorIs(t, startupErr, inventoryErr)
	assert.Equal(t, 1, client.callCount("ListPodSandboxes"))
	assert.Zero(t, client.callCount("PullImage"))
	assert.Zero(t, client.callCount("RunPodSandbox"))
	assert.Zero(t, client.callCount("CreateContainer"))
	assert.Zero(t, client.callCount("StartContainer"))

	logText := criPruneTestLogText(logs)
	assert.Contains(t, logText, "startup preparation failed")
	assert.Contains(t, logText, "stage")
	assert.Contains(t, logText, "preparation")
	assert.Contains(t, logText, "outcome")
	assert.Contains(t, logText, "failed")
	assert.Contains(t, logText, "warm")
	assert.Contains(t, logText, "lazy")
	assert.NotContains(t, logText, secretEndpoint)
	assert.NotContains(t, logText, "/secret/empty-root")

	output, err := service.ExecuteCommand(t.Context(), `{"command":"true"}`)
	require.NoError(t, err)
	assert.NotEmpty(t, output)
	assert.Equal(t, 1, client.callCount("ListPodSandboxes"), "host commands must not retry CRI preparation or prune")

	require.Same(t, startupErr, service.Startup(t.Context()))
	assert.Equal(t, 1, client.callCount("ListPodSandboxes"))
}

func TestShellServiceStartupPreparationMissingIdentity(t *testing.T) {
	logs := criLifecycleTestCaptureLogs(t)
	snapshot := serviceTestMultiSnapshot(t, func(raw *config.ShellConfig) {
		raw.DefaultEnvironment = "local"
		raw.CRI.InstanceName = ""
	})
	client := &criLifecycleTestClient{}
	service, err := newService(snapshot, client)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, service.Close()) })

	err = service.Startup(t.Context())
	require.Error(t, err)
	assert.Contains(t, err.Error(), "instance identity is unavailable")
	assert.NotContains(t, err.Error(), "bot-0")
	assert.Empty(t, client.callsSnapshot())
	assert.Contains(t, criPruneTestLogText(logs), "startup preparation failed")

	output, err := service.ExecuteCommand(t.Context(), `{"command":"true"}`)
	require.NoError(t, err)
	assert.NotEmpty(t, output)
}

func TestShellServiceHostOnlyGlobalCRIPrunePolicy(t *testing.T) {
	t.Run("prune disabled warns and leaves unconfigured sandboxes", func(t *testing.T) {
		logs := criLifecycleTestCaptureLogs(t)
		snapshot := serviceTestMultiSnapshot(t, func(raw *config.ShellConfig) {
			raw.DefaultEnvironment = "local"
			raw.CRI.InstanceName = "workspace"
			raw.Environments = map[string]config.ShellEnvironmentConfig{"local": {Runtime: "host"}}
		})
		client := &criLifecycleTestClient{}
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{{Id: "retired", Labels: environmentLabels("workspace", "retired")}}, nil
		}
		service, err := newService(snapshot, client)
		require.NoError(t, err)
		t.Cleanup(func() { require.NoError(t, service.Close()) })
		require.NoError(t, service.Startup(t.Context()))
		assert.Zero(t, client.callCount("RemovePodSandbox"))
		text := criPruneTestLogText(logs)
		assert.Contains(t, text, "retired")
		assert.Contains(t, text, "pruneUnconfiguredEnvironments")
	})

	t.Run("prune enabled removes unconfigured sandbox", func(t *testing.T) {
		snapshot := serviceTestMultiSnapshot(t, func(raw *config.ShellConfig) {
			raw.DefaultEnvironment = "local"
			raw.CRI.InstanceName = "workspace"
			raw.CRI.PruneUnconfiguredEnvironments = true
			raw.Environments = map[string]config.ShellEnvironmentConfig{"local": {Runtime: "host"}}
		})
		client := &criLifecycleTestClient{}
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{{Id: "retired", Labels: environmentLabels("workspace", "retired")}}, nil
		}
		service, err := newService(snapshot, client)
		require.NoError(t, err)
		t.Cleanup(func() { require.NoError(t, service.Close()) })
		require.NoError(t, service.Startup(t.Context()))
		require.NoError(t, service.Startup(t.Context()))
		assert.Equal(t, 1, client.callCount("RemovePodSandbox"))
		removed := client.callsByName("RemovePodSandbox")
		require.Len(t, removed, 1)
		assert.Equal(t, "retired", removed[0].SandboxID)
	})
}

func TestShellServicePrewarmAndConcurrentExecution(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	snapshot := serviceTestMultiSnapshot(t, nil)
	client := &criLifecycleTestClient{}
	service, err := newService(snapshot, client)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, service.Close()) })
	recorder := serviceTestInstallRuntime(service, client)

	inventoryStarted, inventoryRelease := make(chan struct{}), make(chan struct{})
	warmPullStarted, warmPullRelease := make(chan struct{}), make(chan struct{})
	baseList := client.listPodSandboxes
	client.listPodSandboxes = func(ctx context.Context, selector map[string]string) ([]*runtimeapi.PodSandbox, error) {
		if selector[environmentLabelKey] == "" {
			close(inventoryStarted)
			select {
			case <-inventoryRelease:
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
		return baseList(ctx, selector)
	}
	client.pullImage = func(ctx context.Context, image string) (string, error) {
		if image == "example/warm:test" {
			close(warmPullStarted)
			select {
			case <-warmPullRelease:
			case <-ctx.Done():
				return "", ctx.Err()
			}
		}
		return image, nil
	}
	warmExecutor := service.runtimes["warm"].(*criExecutor)
	guardWait := make(chan struct{})
	var guardWaitOnce sync.Once
	warmExecutor.guardWaitHook = func() {
		guardWaitOnce.Do(func() { close(guardWait) })
	}
	recorder.setStreamHook(func(_ context.Context, open criLifecycleTestOpenCall, stdout, _ io.Writer) StreamOutcome {
		switch open.command() {
		case "printf warm-ok":
			_, _ = io.WriteString(stdout, "warm-ok")
		case "printf lazy-ok":
			_, _ = io.WriteString(stdout, "lazy-ok")
		}
		return StreamOutcome{Established: true}
	})

	startup := make(chan error, 1)
	go func() { startup <- service.Startup(ctx) }()
	criLifecycleTestWaitClosed(t, inventoryStarted, "startup inventory")
	require.Equal(t, []string{"ListPodSandboxes"}, client.methodNames())
	select {
	case err := <-startup:
		t.Fatalf("startup returned before inventory completed: %v", err)
	default:
	}
	close(inventoryRelease)
	require.NoError(t, criLifecycleTestWaitValue(t, startup))
	criLifecycleTestWaitClosed(t, warmPullStarted, "prewarm pull")
	require.Zero(t, client.callCount("RunPodSandbox"))
	require.Equal(t, "example/warm:test", client.callsByName("PullImage")[0].Image)

	warmUse := make(chan string, 1)
	go func() {
		output, err := service.ExecuteCommand(ctx, `{"command":"printf warm-ok"}`)
		if err != nil {
			warmUse <- err.Error()
			return
		}
		warmUse <- output
	}()
	criLifecycleTestWaitClosed(t, guardWait, "warm command to wait on prewarm")

	lazyExecutor := service.runtimes["lazy"].(*criExecutor)
	lazyOutput, err := lazyExecutor.Execute(ctx, Request{
		Command: "printf lazy-ok",
		Shell:   snapshot.Environments["lazy"].Shell,
		Timeout: snapshot.Environments["lazy"].Timeout,
	})
	require.NoError(t, err)
	lazyJSON, err := lazyOutput.JSON()
	require.NoError(t, err)
	require.Contains(t, lazyJSON, `"stdout":"lazy-ok"`)
	assert.Equal(t, 1, client.callCount("RunPodSandbox"))

	close(warmPullRelease)
	output := criLifecycleTestWaitValue(t, warmUse)
	require.Contains(t, output, `"stdout":"warm-ok"`)
	assert.Equal(t, 2, client.callCount("PullImage"))
	assert.Equal(t, 2, client.callCount("RunPodSandbox"))
	assert.Equal(t, 2, client.callCount("CreateContainer"))
	assert.Equal(t, 2, client.callCount("StartContainer"))
}

func TestShellServiceCloseWaitsForPrewarmAndClosesSharedClientOnce(t *testing.T) {
	started, canceled, release := make(chan struct{}), make(chan struct{}), make(chan struct{})
	snapshot := serviceTestMultiSnapshot(t, nil)
	client := &criLifecycleTestClient{}
	client.pullImage = func(ctx context.Context, _ string) (string, error) {
		close(started)
		<-ctx.Done()
		close(canceled)
		<-release
		return "", ctx.Err()
	}
	service, err := newService(snapshot, client)
	require.NoError(t, err)
	var releaseOnce sync.Once
	unblock := func() { releaseOnce.Do(func() { close(release) }) }
	defer unblock()
	require.NoError(t, service.Startup(t.Context()))
	criLifecycleTestWaitClosed(t, started, "prewarm pull")
	require.NoError(t, service.Startup(t.Context()))

	closed := make(chan error, 1)
	go func() { closed <- service.Close() }()
	criLifecycleTestWaitClosed(t, canceled, "prewarm cancellation")
	require.Zero(t, client.callCount("Close"))
	unblock()
	require.NoError(t, criLifecycleTestWaitValue(t, closed))
	require.NoError(t, service.Close())
	assert.Equal(t, 1, client.callCount("Close"))
	assert.Zero(t, client.callCount("RemovePodSandbox"))
	assert.Zero(t, client.callCount("RemoveContainer"))

	_, err = service.ExecuteCommand(t.Context(), `{"command":"true"}`)
	require.ErrorContains(t, err, "service closed")
	_, err = service.ShellInfo(t.Context(), "{}")
	require.ErrorContains(t, err, "service closed")
}

func TestShellServiceCloseDrainsActiveCalls(t *testing.T) {
	started, release := make(chan struct{}), make(chan struct{})
	blocking := &serviceTestBlockingRuntime{started: started, release: release}
	service := serviceTestService(serviceTestHostEffective(t, nil), blocking, nil, nil)
	result := make(chan string, 1)
	go func() {
		output, _ := service.ExecuteCommand(t.Context(), `{"command":"echo hi"}`)
		result <- output
	}()
	criLifecycleTestWaitClosed(t, started, "active command")

	closed := make(chan error, 1)
	go func() { closed <- service.Close() }()
	time.Sleep(20 * time.Millisecond)
	select {
	case err := <-closed:
		t.Fatalf("close returned before active call drained: %v", err)
	default:
	}
	close(release)
	require.NotEmpty(t, criLifecycleTestWaitValue(t, result))
	require.NoError(t, criLifecycleTestWaitValue(t, closed))
	assert.Equal(t, 1, blocking.calls)

	_, err := service.ExecuteCommand(t.Context(), `{"command":"echo hi"}`)
	require.ErrorContains(t, err, "service closed")
	assert.Equal(t, 1, blocking.calls)
}

type serviceTestBlockingRuntime struct {
	started chan struct{}
	release chan struct{}
	calls   int
}

func (r *serviceTestBlockingRuntime) Execute(_ context.Context, _ Request) (Result, error) {
	r.calls++
	close(r.started)
	<-r.release
	return CompletedResult(0, "ok", "", 0, false, ""), nil
}

func TestShellServicePrewarmFailureLogsAndCommandRetries(t *testing.T) {
	logs := criLifecycleTestCaptureLogs(t)
	snapshot := serviceTestMultiSnapshot(t, nil)
	client := &criLifecycleTestClient{}
	service, err := newService(snapshot, client)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, service.Close()) })
	serviceTestInstallRuntime(service, client)

	failed := make(chan struct{})
	var pulls atomic.Int32
	client.pullImage = func(_ context.Context, image string) (string, error) {
		if pulls.Add(1) == 1 {
			close(failed)
			return "", errors.New("test initial pull failure")
		}
		return image, nil
	}
	require.NoError(t, service.Startup(t.Context()))
	criLifecycleTestWaitClosed(t, failed, "first prewarm pull")
	deadline := time.Now().Add(3 * time.Second)
	for !criLifecycleTestLogHasStageOutcome(logs, "prewarm", "failed") {
		if time.Now().After(deadline) {
			t.Fatal("prewarm failure was not logged with a stage and outcome")
		}
		time.Sleep(5 * time.Millisecond)
	}
	assert.Equal(t, "warm", fmt.Sprint(serviceTestLastStageLogs(logs, "prewarm")["environment"]))

	output, err := service.ExecuteCommand(t.Context(), `{"command":"true"}`)
	require.NoError(t, err)
	assert.NotEmpty(t, output)
	assert.Equal(t, int32(2), pulls.Load())
	assert.Equal(t, 1, client.callCount("RunPodSandbox"))
}

func serviceTestLastStageLogs(logs *observer.ObservedLogs, stage string) map[string]any {
	var result map[string]any
	for _, entry := range logs.All() {
		fields := entry.ContextMap()
		if fmt.Sprint(fields["stage"]) == stage {
			result = fields
		}
	}
	return result
}

func TestShellServiceDefaultChangeDoesNotRecreateExistingWorkload(t *testing.T) {
	snapshot := serviceTestMultiSnapshot(t, nil)
	client := &criLifecycleTestClient{}
	first, err := newService(snapshot, client)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, first.Close()) })
	serviceTestInstallRuntime(first, client)
	require.NoError(t, first.Startup(t.Context()))

	deadline := time.Now().Add(3 * time.Second)
	for client.callCount("RunPodSandbox") == 0 {
		if time.Now().After(deadline) {
			t.Fatal("warm prewarm did not create a workload")
		}
		time.Sleep(5 * time.Millisecond)
	}
	// Wait for the warm prewarm attempt to finish and verify the workload.
	for {
		_, err := first.ExecuteCommand(t.Context(), `{"command":"true"}`)
		if err == nil {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("warm workload did not become ready: %v", err)
		}
		time.Sleep(5 * time.Millisecond)
	}
	require.Equal(t, 1, client.callCount("RunPodSandbox"))

	changed := snapshot
	changed.DefaultEnvironment = "lazy"
	second, err := newService(changed, client)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, second.Close()) })
	serviceTestInstallRuntime(second, client)
	require.NoError(t, second.Startup(t.Context()))
	output, err := second.ExecuteCommand(t.Context(), `{"command":"true"}`)
	require.NoError(t, err)
	assert.NotEmpty(t, output)
	assert.Equal(t, 2, client.callCount("RunPodSandbox"))
	assert.Zero(t, client.callCount("RemovePodSandbox"))
	assert.Zero(t, client.callCount("RemoveContainer"))
	runs := client.callsByName("RunPodSandbox")
	require.Len(t, runs, 2)
	assert.Equal(t, "warm", runs[0].RunSandboxConfig.Labels[environmentLabelKey])
	assert.Equal(t, "lazy", runs[1].RunSandboxConfig.Labels[environmentLabelKey])
}
