package shell

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net"
	"net/http"
	"net/http/httptest"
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
	return &Service{
		effective:  effective,
		runtime:    runtime,
		cri:        cri,
		authorizer: actorScopeAuthorizer{},
		filesystem: filesystemService,
	}
}

func serviceTestHostEffective(t *testing.T, mutate func(*config.ShellEffective)) config.ShellEffective {
	t.Helper()
	raw := config.DefaultShellConfig()
	raw.Enabled = true
	raw.Runtime = "host"
	effective, err := raw.Effective()
	require.NoError(t, err)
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
			infoOutput, err := infoService.ShellInfo(tc.ctx(t), "{}")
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
				assert.NotContains(t, extraErr.Error(), "takes no parameters")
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

	t.Run("runtime error returned unchanged", func(t *testing.T) {
		runtimeErr := errors.New("execute_command host launch stage failed: sentinel")
		runtime := &serviceTestRuntime{err: runtimeErr}
		service := serviceTestService(effective, runtime, nil, nil)
		_, err := service.ExecuteCommand(ctx, `{"command":"echo hi"}`)
		require.Error(t, err)
		assert.Equal(t, runtimeErr, err)
		assert.Equal(t, 1, runtime.callCount())
	})

	t.Run("result JSON returned as string", func(t *testing.T) {
		result := CompletedResult(7, "out", "err", 1250*time.Millisecond, true, "")
		expected, err := result.JSON()
		require.NoError(t, err)
		runtime := &serviceTestRuntime{result: result}
		service := serviceTestService(effective, runtime, nil, nil)
		output, err := service.ExecuteCommand(ctx, `{"command":"echo hi"}`)
		require.NoError(t, err)
		assert.Equal(t, expected, output)
	})
}

func serviceTestCRIStreamTool(
	t *testing.T,
	targetURL string,
	mutate func(*config.ShellEffective),
) Tool {
	t.Helper()
	effective := serviceTestCRIEffective(t, mutate)
	client := &criLifecycleTestClient{}
	executor, err := newCRIExecutor(effective, client, "bot-123")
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
		startupErr := errors.New("CRI start stage failed: sentinel")
		closeErr := errors.New("CRI close stage failed: sentinel")
		criFake := &serviceTestCRI{startupErr: startupErr, closeErr: closeErr}
		service := serviceTestService(serviceTestCRIEffective(t, nil), criFake, criFake, nil)

		err := service.Startup(t.Context())
		require.ErrorIs(t, err, startupErr)
		assert.Equal(t, int64(1), criFake.startupCalls.Load())

		err = service.Close()
		require.ErrorIs(t, err, closeErr)
		assert.Equal(t, int64(1), criFake.closeCalls.Load())

		err = service.Close()
		require.ErrorIs(t, err, closeErr)
		assert.Equal(t, int64(1), criFake.closeCalls.Load())
	})

	t.Run("cri startup success returns nil after calling StartupEnsure", func(t *testing.T) {
		criFake := &serviceTestCRI{}
		service := serviceTestService(serviceTestCRIEffective(t, nil), criFake, criFake, nil)
		require.NoError(t, service.Startup(t.Context()))
		assert.Equal(t, int64(1), criFake.startupCalls.Load())
	})
}

func TestShellServiceMissingIdentityStartupAndInfo(t *testing.T) {
	_ = criLifecycleTestCaptureLogs(t)
	effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
		effective.CRI.InstanceName = ""
	})
	client := &criLifecycleTestClient{}
	executor, err := newCRIExecutor(effective, client, "")
	require.NoError(t, err)
	service := serviceTestService(effective, executor, executor, nil)

	startupErr := service.Startup(t.Context())
	require.Error(t, startupErr)
	assert.Contains(t, startupErr.Error(), "instance identity is unavailable")
	assert.Empty(t, client.callsSnapshot(), "identity failure must not contact CRI")

	output, err := service.ShellInfo(t.Context(), "{}")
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
		service, err := NewService(ServiceOptions{Config: effective, BotID: 0})
		require.NoError(t, err)

		effective.Host.InheritEnv[0] = "MUTATED"
		effective.CRI.Command[0] = "MUTATED"
		assert.Equal(t, "PATH", service.effective.Host.InheritEnv[0])
		assert.Equal(t, "sleep", service.effective.CRI.Command[0])
	})

	t.Run("cri NewService uses configured instance name without bot id", func(t *testing.T) {
		effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.RuntimeEndpoint = fmt.Sprintf(
				"unix://%s",
				filepath.Join(t.TempDir(), "missing.sock"),
			)
			effective.CRI.InstanceName = "configured-instance"
		})
		service, err := NewService(ServiceOptions{Config: effective, BotID: 0})
		require.NoError(t, err)
		t.Cleanup(func() { _ = service.Close() })
		executor, ok := service.cri.(*criExecutor)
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
		service, err := NewService(ServiceOptions{Config: effective, BotID: 42})
		require.NoError(t, err)
		t.Cleanup(func() { _ = service.Close() })
		executor, ok := service.cri.(*criExecutor)
		require.True(t, ok)
		assert.Equal(t, "bot-42", executor.instanceName)
	})

	t.Run("cri NewService rejects invalid endpoint", func(t *testing.T) {
		effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.RuntimeEndpoint = "not-a-unix-endpoint"
		})
		_, err := NewService(ServiceOptions{Config: effective})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.cri.runtimeEndpoint")
	})

	t.Run("unknown runtime rejected", func(t *testing.T) {
		effective := serviceTestHostEffective(t, func(effective *config.ShellEffective) {
			effective.Runtime = "container"
		})
		_, err := NewService(ServiceOptions{Config: effective})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.runtime")
	})
}
