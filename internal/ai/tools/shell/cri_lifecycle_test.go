package shell

import (
	"context"
	"errors"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

type criLifecycleTestCall struct {
	Method           string
	Ctx              context.Context
	Image            string
	Selector         map[string]string
	SandboxID        string
	ContainerID      string
	Argv             []string
	ContainerConfig  *runtimeapi.ContainerConfig
	SandboxConfig    *runtimeapi.PodSandboxConfig
	RunSandboxConfig *runtimeapi.PodSandboxConfig
}

type criLifecycleTestClient struct {
	mu    sync.Mutex
	calls []criLifecycleTestCall
	next  atomic.Int64

	listPodSandboxes func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error)
	podSandboxStatus func(context.Context, string) (*runtimeapi.PodSandboxStatus, error)
	listContainers   func(context.Context, string) ([]*runtimeapi.Container, error)
	containerStatus  func(context.Context, string) (*runtimeapi.ContainerStatus, error)
	runPodSandbox    func(context.Context, *runtimeapi.PodSandboxConfig) (string, error)
	removePodSandbox func(context.Context, string) error
	createContainer  func(context.Context, string, *runtimeapi.ContainerConfig, *runtimeapi.PodSandboxConfig) (string, error)
	startContainer   func(context.Context, string) error
	removeContainer  func(context.Context, string) error
	imageStatus      func(context.Context, string) (*runtimeapi.Image, error)
	pullImage        func(context.Context, string) (string, error)
	exec             func(context.Context, string, []string) (string, error)
	close            func() error
}

func (c *criLifecycleTestClient) record(call criLifecycleTestCall) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.calls = append(c.calls, call)
}

func (c *criLifecycleTestClient) ListPodSandboxes(ctx context.Context, selector map[string]string) ([]*runtimeapi.PodSandbox, error) {
	c.record(criLifecycleTestCall{Method: "ListPodSandboxes", Ctx: ctx, Selector: maps.Clone(selector)})
	if c.listPodSandboxes != nil {
		return c.listPodSandboxes(ctx, maps.Clone(selector))
	}
	return nil, nil
}

func (c *criLifecycleTestClient) PodSandboxStatus(ctx context.Context, id string) (*runtimeapi.PodSandboxStatus, error) {
	c.record(criLifecycleTestCall{Method: "PodSandboxStatus", Ctx: ctx, SandboxID: id})
	if c.podSandboxStatus != nil {
		return c.podSandboxStatus(ctx, id)
	}
	return nil, errors.New("unexpected PodSandboxStatus call: configure the fake client hook")
}

func (c *criLifecycleTestClient) ListContainers(ctx context.Context, sandboxID string) ([]*runtimeapi.Container, error) {
	c.record(criLifecycleTestCall{Method: "ListContainers", Ctx: ctx, SandboxID: sandboxID})
	if c.listContainers != nil {
		return c.listContainers(ctx, sandboxID)
	}
	return nil, nil
}

func (c *criLifecycleTestClient) ContainerStatus(ctx context.Context, id string) (*runtimeapi.ContainerStatus, error) {
	c.record(criLifecycleTestCall{Method: "ContainerStatus", Ctx: ctx, ContainerID: id})
	if c.containerStatus != nil {
		return c.containerStatus(ctx, id)
	}
	return nil, errors.New("unexpected ContainerStatus call: configure the fake client hook")
}

func (c *criLifecycleTestClient) RunPodSandbox(ctx context.Context, cfg *runtimeapi.PodSandboxConfig) (string, error) {
	c.record(criLifecycleTestCall{Method: "RunPodSandbox", Ctx: ctx, RunSandboxConfig: cfg})
	if c.runPodSandbox != nil {
		return c.runPodSandbox(ctx, cfg)
	}
	return fmt.Sprintf("sandbox-%d", c.next.Add(1)), nil
}

func (c *criLifecycleTestClient) RemovePodSandbox(ctx context.Context, id string) error {
	c.record(criLifecycleTestCall{Method: "RemovePodSandbox", Ctx: ctx, SandboxID: id})
	if c.removePodSandbox != nil {
		return c.removePodSandbox(ctx, id)
	}
	return nil
}

func (c *criLifecycleTestClient) CreateContainer(
	ctx context.Context,
	sandboxID string,
	cfg *runtimeapi.ContainerConfig,
	sandboxCfg *runtimeapi.PodSandboxConfig,
) (string, error) {
	c.record(criLifecycleTestCall{
		Method:          "CreateContainer",
		Ctx:             ctx,
		SandboxID:       sandboxID,
		ContainerConfig: cfg,
		SandboxConfig:   sandboxCfg,
	})
	if c.createContainer != nil {
		return c.createContainer(ctx, sandboxID, cfg, sandboxCfg)
	}
	return fmt.Sprintf("container-%d", c.next.Add(1)), nil
}

func (c *criLifecycleTestClient) StartContainer(ctx context.Context, id string) error {
	c.record(criLifecycleTestCall{Method: "StartContainer", Ctx: ctx, ContainerID: id})
	if c.startContainer != nil {
		return c.startContainer(ctx, id)
	}
	return nil
}

func (c *criLifecycleTestClient) RemoveContainer(ctx context.Context, id string) error {
	c.record(criLifecycleTestCall{Method: "RemoveContainer", Ctx: ctx, ContainerID: id})
	if c.removeContainer != nil {
		return c.removeContainer(ctx, id)
	}
	return nil
}

func (c *criLifecycleTestClient) ImageStatus(ctx context.Context, image string) (*runtimeapi.Image, error) {
	c.record(criLifecycleTestCall{Method: "ImageStatus", Ctx: ctx, Image: image})
	if c.imageStatus != nil {
		return c.imageStatus(ctx, image)
	}
	return nil, errors.New("unexpected ImageStatus call: configure the fake client hook")
}

func (c *criLifecycleTestClient) PullImage(ctx context.Context, image string) (string, error) {
	c.record(criLifecycleTestCall{Method: "PullImage", Ctx: ctx, Image: image})
	if c.pullImage != nil {
		return c.pullImage(ctx, image)
	}
	return "pulled-image-ref", nil
}

func (c *criLifecycleTestClient) Exec(ctx context.Context, containerID string, argv []string) (string, error) {
	c.record(criLifecycleTestCall{
		Method:      "Exec",
		Ctx:         ctx,
		ContainerID: containerID,
		Argv:        append([]string(nil), argv...),
	})
	if c.exec != nil {
		return c.exec(ctx, containerID, argv)
	}
	return "", errors.New("unexpected direct Exec call")
}

func (c *criLifecycleTestClient) Close() error {
	c.record(criLifecycleTestCall{Method: "Close", Ctx: context.Background()})
	if c.close != nil {
		return c.close()
	}
	return nil
}

func (c *criLifecycleTestClient) callsSnapshot() []criLifecycleTestCall {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]criLifecycleTestCall, len(c.calls))
	copy(out, c.calls)
	return out
}

func (c *criLifecycleTestClient) methodNames() []string {
	calls := c.callsSnapshot()
	names := make([]string, len(calls))
	for i, call := range calls {
		names[i] = call.Method
	}
	return names
}

func (c *criLifecycleTestClient) callCount(method string) int {
	count := 0
	for _, call := range c.callsSnapshot() {
		if call.Method == method {
			count++
		}
	}
	return count
}

func (c *criLifecycleTestClient) callsByName(method string) []criLifecycleTestCall {
	out := make([]criLifecycleTestCall, 0)
	for _, call := range c.callsSnapshot() {
		if call.Method == method {
			out = append(out, call)
		}
	}
	return out
}

type criLifecycleTestExitError struct {
	code int
}

func (e criLifecycleTestExitError) Error() string {
	return fmt.Sprintf("exit status %d", e.code)
}

func (e criLifecycleTestExitError) ExitStatus() int {
	return e.code
}

type criLifecycleTestOpenCall struct {
	Ctx         context.Context
	ContainerID string
	Argv        []string
}

func (c criLifecycleTestOpenCall) command() string {
	if len(c.Argv) <= 6 {
		return ""
	}
	return c.Argv[6]
}

func (c criLifecycleTestOpenCall) marker() string {
	if len(c.Argv) == 0 {
		return ""
	}
	return c.Argv[len(c.Argv)-1]
}

type criLifecycleTestStreamCall struct {
	Ctx    context.Context
	Open   criLifecycleTestOpenCall
	Stdout io.Writer
	Stderr io.Writer
}

type criLifecycleTestStreamRecorder struct {
	mu         sync.Mutex
	opens      []criLifecycleTestOpenCall
	streams    []criLifecycleTestStreamCall
	bySession  map[*execSession]criLifecycleTestOpenCall
	openHook   func(context.Context, string, []string) error
	streamHook func(context.Context, criLifecycleTestOpenCall, io.Writer, io.Writer) StreamOutcome
}

func newCRILifecycleTestStreamRecorder() *criLifecycleTestStreamRecorder {
	return &criLifecycleTestStreamRecorder{
		bySession: make(map[*execSession]criLifecycleTestOpenCall),
	}
}

func (r *criLifecycleTestStreamRecorder) install(executor *criExecutor) {
	executor.openSession = func(ctx context.Context, _ criClient, containerID string, argv []string) (*execSession, error) {
		open := criLifecycleTestOpenCall{
			Ctx:         ctx,
			ContainerID: containerID,
			Argv:        append([]string(nil), argv...),
		}
		r.mu.Lock()
		r.opens = append(r.opens, open)
		hook := r.openHook
		r.mu.Unlock()
		if hook != nil {
			if err := hook(ctx, containerID, argv); err != nil {
				return nil, err
			}
		}
		session := &execSession{}
		r.mu.Lock()
		r.bySession[session] = open
		r.mu.Unlock()
		return session, nil
	}
	executor.streamSession = func(ctx context.Context, session *execSession, stdout, stderr io.Writer) StreamOutcome {
		r.mu.Lock()
		open := r.bySession[session]
		r.streams = append(r.streams, criLifecycleTestStreamCall{
			Ctx:    ctx,
			Open:   open,
			Stdout: stdout,
			Stderr: stderr,
		})
		hook := r.streamHook
		r.mu.Unlock()
		if hook != nil {
			return hook(ctx, open, stdout, stderr)
		}
		return StreamOutcome{Established: true}
	}
}

func (r *criLifecycleTestStreamRecorder) setOpenHook(hook func(context.Context, string, []string) error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.openHook = hook
}

func (r *criLifecycleTestStreamRecorder) setStreamHook(
	hook func(context.Context, criLifecycleTestOpenCall, io.Writer, io.Writer) StreamOutcome,
) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.streamHook = hook
}

func (r *criLifecycleTestStreamRecorder) openCalls() []criLifecycleTestOpenCall {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]criLifecycleTestOpenCall, len(r.opens))
	copy(out, r.opens)
	return out
}

func (r *criLifecycleTestStreamRecorder) streamCalls() []criLifecycleTestStreamCall {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]criLifecycleTestStreamCall, len(r.streams))
	copy(out, r.streams)
	return out
}

func (r *criLifecycleTestStreamRecorder) opensForCommand(command string) []criLifecycleTestOpenCall {
	all := r.openCalls()
	out := make([]criLifecycleTestOpenCall, 0)
	for _, open := range all {
		if open.command() == command {
			out = append(out, open)
		}
	}
	return out
}

func criLifecycleTestEffective(t *testing.T, mutate func(*config.ShellEffective)) config.ShellEffective {
	t.Helper()
	raw := config.DefaultShellConfig()
	raw.Enabled = true
	raw.Runtime = "cri"
	raw.CRI.Image = "example/shell:test"
	effective, err := raw.Effective()
	require.NoError(t, err)
	if mutate != nil {
		mutate(&effective)
	}
	return effective
}

func criLifecycleTestNewExecutor(
	t *testing.T,
	effective config.ShellEffective,
	client criClient,
	instanceName string,
) *criExecutor {
	t.Helper()
	executor, err := newCRIExecutor(effective, client, instanceName)
	require.NoError(t, err)
	return executor
}

func criLifecycleTestSandboxMetadata(instanceName string) *runtimeapi.PodSandboxMetadata {
	return &runtimeapi.PodSandboxMetadata{
		Name:      fmt.Sprintf("%s%s", workloadSandboxNamePrefix, instanceName),
		Uid:       "0123456789abcdef0123456789abcdef",
		Namespace: workloadNamespace,
		Attempt:   workloadMetadataAttempt,
	}
}

func criLifecycleTestSandbox(id, instanceName string) *runtimeapi.PodSandbox {
	return &runtimeapi.PodSandbox{
		Id:          id,
		Metadata:    criLifecycleTestSandboxMetadata(instanceName),
		Labels:      ownershipLabels(instanceName),
		Annotations: map[string]string{sandboxSeccompKey: "RuntimeDefault"},
	}
}

func criLifecycleTestExpectedContainer(id, instanceName string) *runtimeapi.Container {
	return &runtimeapi.Container{
		Id:           id,
		PodSandboxId: "sandbox-1",
		Metadata:     &runtimeapi.ContainerMetadata{Name: containerName, Attempt: workloadMetadataAttempt},
		Labels:       ownershipLabels(instanceName),
	}
}

func criLifecycleTestContainerStatus(
	id, hash string,
	state runtimeapi.ContainerState,
	startedAt time.Time,
) *runtimeapi.ContainerStatus {
	status := &runtimeapi.ContainerStatus{
		Id:    id,
		State: state,
	}
	if hash != "" {
		status.Annotations = map[string]string{configHashAnnotationKey: hash}
	}
	if !startedAt.IsZero() {
		status.StartedAt = startedAt.UnixNano()
	}
	return status
}

func criLifecycleTestWireRunning(
	client *criLifecycleTestClient,
	executor *criExecutor,
	instanceName string,
	startedAt time.Time,
) {
	const sandboxID = "sandbox-1"
	const containerID = "container-1"
	hash := executor.model.ConfigHash()
	client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
		return []*runtimeapi.PodSandbox{criLifecycleTestSandbox(sandboxID, instanceName)}, nil
	}
	client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
		return &runtimeapi.PodSandboxStatus{
			Id:          sandboxID,
			State:       runtimeapi.PodSandboxState_SANDBOX_READY,
			Annotations: map[string]string{sandboxSeccompKey: "RuntimeDefault"},
		}, nil
	}
	client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
		return []*runtimeapi.Container{criLifecycleTestExpectedContainer(containerID, instanceName)}, nil
	}
	client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
		return criLifecycleTestContainerStatus(
			id,
			hash,
			runtimeapi.ContainerState_CONTAINER_RUNNING,
			startedAt,
		), nil
	}
}

func criLifecycleTestWireSingle(
	client *criLifecycleTestClient,
	sandboxState runtimeapi.PodSandboxState,
	containers []*runtimeapi.Container,
) {
	const instanceName = "bot-123"
	const sandboxID = "sandbox-1"
	client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
		return []*runtimeapi.PodSandbox{criLifecycleTestSandbox(sandboxID, instanceName)}, nil
	}
	client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
		return &runtimeapi.PodSandboxStatus{
			Id:          sandboxID,
			Metadata:    criLifecycleTestSandboxMetadata(instanceName),
			State:       sandboxState,
			Annotations: map[string]string{sandboxSeccompKey: "RuntimeDefault"},
		}, nil
	}
	client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
		return containers, nil
	}
}

func criLifecycleTestCaptureLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, logs := observer.New(zapcore.DebugLevel)
	logger := logging.GetLogger()
	original := logger.SugaredLogger
	logger.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() {
		logger.SugaredLogger = original
	})
	return logs
}

func criLifecycleTestLogHasStageOutcome(logs *observer.ObservedLogs, stage, outcome string) bool {
	for _, entry := range logs.All() {
		fields := entry.ContextMap()
		if fmt.Sprint(fields["component"]) == criLifecycleComponent &&
			fmt.Sprint(fields["stage"]) == stage &&
			fmt.Sprint(fields["outcome"]) == outcome {
			return true
		}
	}
	return false
}

func criLifecycleTestLogText(entry observer.LoggedEntry) string {
	parts := []string{entry.Message, fmt.Sprintf("%v", entry.ContextMap()), fmt.Sprintf("%+v", entry.Context)}
	return strings.Join(parts, " ")
}

func criLifecycleTestAssertLogsClean(t *testing.T, logs *observer.ObservedLogs, forbidden ...string) {
	t.Helper()
	for _, entry := range logs.All() {
		fields := entry.ContextMap()
		assert.Equal(t, criLifecycleComponent, fmt.Sprint(fields["component"]), "entry: %s", entry.Message)
		assert.NotEmpty(t, fields["stage"], "entry: %s", entry.Message)
		assert.NotEmpty(t, fields["outcome"], "entry: %s", entry.Message)
		text := criLifecycleTestLogText(entry)
		for _, value := range forbidden {
			if value == "" {
				continue
			}
			assert.NotContains(t, text, value)
		}
	}
}

func TestCRILifecycleConstructorIdentityAndClose(t *testing.T) {
	effective := criLifecycleTestEffective(t, nil)
	client := &criLifecycleTestClient{}
	executor := criLifecycleTestNewExecutor(t, effective, client, "")

	discovery := executor.Discover(t.Context())
	assert.Equal(t, criStatusUnavailable, discovery.Status)
	assert.False(t, discovery.RecreationPending)
	require.Error(t, discovery.Err)
	assert.Contains(t, discovery.Err.Error(), "instanceName")
	assert.NotContains(t, discovery.Err.Error(), "bot-0")

	err := executor.StartupEnsure(t.Context())
	require.Error(t, err)
	assert.Contains(t, err.Error(), "instanceName")
	assert.NotContains(t, err.Error(), "bot-0")

	_, err = executor.Execute(t.Context(), Request{
		Command: "true",
		Shell:   effective.Shell,
		Timeout: effective.Timeout,
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "instanceName")
	assert.Empty(t, client.callsSnapshot())

	_, err = newCRIExecutor(effective, nil, "configured-instance")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "CRI config stage")
	assert.Contains(t, err.Error(), "CRI client")

	invalid := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
		effective.CRI.Image = ""
	})
	_, err = newCRIExecutor(invalid, client, "configured-instance")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "CRI config stage")
	assert.Contains(t, err.Error(), "shell.cri.image")

	configuredClient := &criLifecycleTestClient{}
	configured := criLifecycleTestNewExecutor(t, effective, configuredClient, "configured-instance")
	discovery = configured.Discover(t.Context())
	assert.Equal(t, criStatusMissing, discovery.Status)
	calls := configuredClient.callsByName("ListPodSandboxes")
	require.Len(t, calls, 1)
	assert.Equal(t, ownershipLabels("configured-instance"), calls[0].Selector)
	assert.Empty(t, configuredClient.callsByName("RemovePodSandbox"))
	assert.Empty(t, configuredClient.callsByName("RunPodSandbox"))
	assert.Empty(t, configuredClient.callsByName("CreateContainer"))
	assert.Empty(t, configuredClient.callsByName("StartContainer"))
	assert.Empty(t, configuredClient.callsByName("Exec"))

	closeErr := errors.New("close failure")
	configuredClient.close = func() error { return closeErr }
	require.ErrorIs(t, configured.Close(), closeErr)
	require.ErrorIs(t, configured.Close(), closeErr)
	assert.Equal(t, 1, configuredClient.callCount("Close"))
}

func TestCRIDiscoveryClassificationMatrix(t *testing.T) {
	const instanceName = "bot-123"
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)

	type testCase struct {
		name        string
		effective   func(*config.ShellEffective)
		configure   func(client *criLifecycleTestClient, executor *criExecutor)
		want        criStatus
		wantPending bool
		check       func(t *testing.T, discovery criDiscovery, client *criLifecycleTestClient, executor *criExecutor)
	}

	cases := []testCase{
		{
			name: "missing no sandbox",
			configure: func(client *criLifecycleTestClient, _ *criExecutor) {
				client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
					return nil, nil
				}
			},
			want:        criStatusMissing,
			wantPending: true,
			check: func(t *testing.T, discovery criDiscovery, client *criLifecycleTestClient, _ *criExecutor) {
				assert.Empty(t, discovery.SandboxID)
				assert.Empty(t, discovery.ContainerID)
				assert.False(t, discovery.HasStartTimestamp)
				assert.Nil(t, discovery.Err)
				assert.Equal(t, []string{"ListPodSandboxes"}, client.methodNames())
			},
		},
		{
			name: "missing ready sandbox without workload",
			configure: func(client *criLifecycleTestClient, executor *criExecutor) {
				criLifecycleTestWireSingle(
					client,
					runtimeapi.PodSandboxState_SANDBOX_READY,
					nil,
				)
				_ = executor
			},
			want:        criStatusMissing,
			wantPending: true,
			check: func(t *testing.T, discovery criDiscovery, client *criLifecycleTestClient, _ *criExecutor) {
				assert.Equal(t, "sandbox-1", discovery.SandboxID)
				assert.Empty(t, discovery.ContainerID)
				assert.Equal(t, []string{"ListPodSandboxes", "PodSandboxStatus", "ListContainers"}, client.methodNames())
			},
		},
		{
			name: "unready sandbox without workload",
			configure: func(client *criLifecycleTestClient, _ *criExecutor) {
				criLifecycleTestWireSingle(
					client,
					runtimeapi.PodSandboxState_SANDBOX_NOTREADY,
					nil,
				)
			},
			want:        criStatusUnready,
			wantPending: true,
			check: func(t *testing.T, discovery criDiscovery, _ *criLifecycleTestClient, _ *criExecutor) {
				assert.Equal(t, "sandbox-1", discovery.SandboxID)
				assert.Empty(t, discovery.ContainerID)
			},
		},
		{
			name: "unready sandbox with expected container",
			configure: func(client *criLifecycleTestClient, _ *criExecutor) {
				criLifecycleTestWireSingle(
					client,
					runtimeapi.PodSandboxState_SANDBOX_NOTREADY,
					[]*runtimeapi.Container{
						criLifecycleTestExpectedContainer("container-1", instanceName),
					},
				)
			},
			want:        criStatusUnready,
			wantPending: true,
			check: func(t *testing.T, discovery criDiscovery, client *criLifecycleTestClient, _ *criExecutor) {
				assert.Equal(t, "sandbox-1", discovery.SandboxID)
				assert.Equal(t, "container-1", discovery.ContainerID)
				assert.Empty(t, client.callsByName("ContainerStatus"))
			},
		},
		{
			name: "running below lifetime",
			effective: func(effective *config.ShellEffective) {
				effective.CRI.Lifetime = 10 * time.Second
			},
			configure: func(client *criLifecycleTestClient, executor *criExecutor) {
				criLifecycleTestWireRunning(client, executor, instanceName, now.Add(-9*time.Second))
			},
			want:        criStatusRunning,
			wantPending: false,
			check: func(t *testing.T, discovery criDiscovery, _ *criLifecycleTestClient, _ *criExecutor) {
				assert.Equal(t, "container-1", discovery.ContainerID)
				assert.Equal(t, "sandbox-1", discovery.SandboxID)
				assert.True(t, discovery.HasStartTimestamp)
				assert.True(t, discovery.StartedAt.Equal(now.Add(-9*time.Second)))
				assert.Nil(t, discovery.Err)
			},
		},
		{
			name: "expired at exact lifetime boundary",
			effective: func(effective *config.ShellEffective) {
				effective.CRI.Lifetime = 10 * time.Second
			},
			configure: func(client *criLifecycleTestClient, executor *criExecutor) {
				criLifecycleTestWireRunning(client, executor, instanceName, now.Add(-10*time.Second))
			},
			want:        criStatusExpired,
			wantPending: true,
			check: func(t *testing.T, discovery criDiscovery, _ *criLifecycleTestClient, _ *criExecutor) {
				assert.Equal(t, "container-1", discovery.ContainerID)
				assert.True(t, discovery.HasStartTimestamp)
			},
		},
		{
			name: "unlimited lifetime never expires",
			effective: func(effective *config.ShellEffective) {
				effective.CRI.Lifetime = 0
			},
			configure: func(client *criLifecycleTestClient, executor *criExecutor) {
				criLifecycleTestWireRunning(client, executor, instanceName, now.Add(-1000*time.Hour))
			},
			want:        criStatusRunning,
			wantPending: false,
		},
		{
			name: "outdated hash",
			configure: func(client *criLifecycleTestClient, executor *criExecutor) {
				criLifecycleTestWireSingle(
					client,
					runtimeapi.PodSandboxState_SANDBOX_READY,
					[]*runtimeapi.Container{
						criLifecycleTestExpectedContainer("container-1", instanceName),
					},
				)
				client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
					return criLifecycleTestContainerStatus(
						"container-1",
						"sha256:stale",
						runtimeapi.ContainerState_CONTAINER_RUNNING,
						now.Add(-time.Minute),
					), nil
				}
			},
			want:        criStatusOutdated,
			wantPending: true,
			check: func(t *testing.T, discovery criDiscovery, _ *criLifecycleTestClient, _ *criExecutor) {
				assert.Equal(t, "sha256:stale", discovery.StoredConfigHash)
				assert.Equal(t, "container-1", discovery.ContainerID)
				assert.True(t, discovery.HasStartTimestamp)
			},
		},
		{
			name: "configured instance works without bot id",
			configure: func(client *criLifecycleTestClient, executor *criExecutor) {
				criLifecycleTestWireRunning(client, executor, "configured-instance", now.Add(-time.Minute))
			},
			want:        criStatusRunning,
			wantPending: false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			effective := criLifecycleTestEffective(t, tc.effective)
			client := &criLifecycleTestClient{}
			instance := instanceName
			if tc.name == "configured instance works without bot id" {
				instance = "configured-instance"
			}
			executor := criLifecycleTestNewExecutor(t, effective, client, instance)
			executor.clock = func() time.Time { return now }
			if tc.configure != nil {
				func() {
					if tc.name == "configured instance works without bot id" {
						criLifecycleTestWireRunning(client, executor, "configured-instance", now.Add(-time.Minute))
						return
					}
					tc.configure(client, executor)
				}()
			}
			discovery := executor.Discover(t.Context())
			assert.Equal(t, tc.want, discovery.Status)
			assert.Equal(t, tc.wantPending, discovery.RecreationPending)
			if tc.check != nil {
				tc.check(t, discovery, client, executor)
			}
			for _, call := range client.callsSnapshot() {
				switch call.Method {
				case "RunPodSandbox", "RemovePodSandbox", "CreateContainer", "StartContainer", "RemoveContainer", "ImageStatus", "PullImage", "Exec":
					t.Fatalf("Discover called non-read-only method %s", call.Method)
				}
			}
		})
	}

	for _, state := range []runtimeapi.ContainerState{
		runtimeapi.ContainerState_CONTAINER_CREATED,
		runtimeapi.ContainerState_CONTAINER_EXITED,
		runtimeapi.ContainerState_CONTAINER_UNKNOWN,
	} {
		t.Run(fmt.Sprintf("stopped state %s", state.String()), func(t *testing.T) {
			effective := criLifecycleTestEffective(t, nil)
			client := &criLifecycleTestClient{}
			executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
			executor.clock = func() time.Time { return now }
			criLifecycleTestWireSingle(
				client,
				runtimeapi.PodSandboxState_SANDBOX_READY,
				[]*runtimeapi.Container{
					criLifecycleTestExpectedContainer("container-1", instanceName),
				},
			)
			client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
				return criLifecycleTestContainerStatus("container-1", executor.model.ConfigHash(), state, now.Add(-time.Minute)), nil
			}
			discovery := executor.Discover(t.Context())
			assert.Equal(t, criStatusStopped, discovery.Status)
			assert.True(t, discovery.RecreationPending)
			assert.Equal(t, "container-1", discovery.ContainerID)
			assert.Equal(t, executor.model.ConfigHash(), discovery.StoredConfigHash)
			assert.True(t, discovery.HasStartTimestamp)
			assert.Nil(t, discovery.Err)
		})
	}
}

func TestCRIDiscoveryUnavailableAndConflicts(t *testing.T) {
	const instanceName = "bot-123"
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
	sentinel := errors.New("runtime discovery exploded")

	t.Run("list pod sandboxes error is unavailable", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return nil, sentinel
		}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		executor.clock = func() time.Time { return now }
		discovery := executor.Discover(t.Context())
		assert.Equal(t, criStatusUnavailable, discovery.Status)
		assert.False(t, discovery.RecreationPending)
		require.Error(t, discovery.Err)
		assert.ErrorIs(t, discovery.Err, sentinel)
		assert.Contains(t, discovery.Err.Error(), "CRI connect/discovery")
		assert.Contains(t, discovery.Err.Error(), "shell.cri.runtimeEndpoint")
		assert.Contains(t, discovery.Err.Error(), "retry")
		assert.Equal(t, []string{"ListPodSandboxes"}, client.methodNames())
	})

	t.Run("pod sandbox status error and nil status are unavailable", func(t *testing.T) {
		for _, nilStatus := range []bool{false, true} {
			t.Run(fmt.Sprintf("nil=%t", nilStatus), func(t *testing.T) {
				effective := criLifecycleTestEffective(t, nil)
				client := &criLifecycleTestClient{}
				executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
				executor.clock = func() time.Time { return now }
				client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
					return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceName)}, nil
				}
				client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
					if nilStatus {
						return nil, nil //nolint:nilnil // Simulate an RPC response carrying no status object.
					}
					return nil, sentinel
				}
				discovery := executor.Discover(t.Context())
				assert.Equal(t, criStatusUnavailable, discovery.Status)
				assert.False(t, discovery.RecreationPending)
				require.Error(t, discovery.Err)
				assert.Contains(t, discovery.Err.Error(), "CRI connect/discovery")
				if !nilStatus {
					assert.ErrorIs(t, discovery.Err, sentinel)
				}
				assert.Equal(t, "sandbox-1", discovery.SandboxID)
				assert.Empty(t, client.callsByName("ListContainers"))
			})
		}
	})

	t.Run("sandbox status identity mismatch or empty is unavailable", func(t *testing.T) {
		for _, statusID := range []string{"sandbox-other", ""} {
			t.Run(fmt.Sprintf("status id %q", statusID), func(t *testing.T) {
				effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
					effective.CRI.ConflictPolicy = "Recreate"
				})
				client := &criLifecycleTestClient{}
				executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
				executor.clock = func() time.Time { return now }
				recorder := newCRILifecycleTestStreamRecorder()
				recorder.install(executor)
				client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
					return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceName)}, nil
				}
				client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
					return &runtimeapi.PodSandboxStatus{
						Id:       statusID,
						Metadata: criLifecycleTestSandboxMetadata(instanceName),
						State:    runtimeapi.PodSandboxState_SANDBOX_READY,
					}, nil
				}
				client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
					return []*runtimeapi.Container{criLifecycleTestExpectedContainer("container-1", instanceName)}, nil
				}

				discovery := executor.Discover(t.Context())
				assert.Equal(t, criStatusUnavailable, discovery.Status)
				assert.False(t, discovery.RecreationPending)
				require.Error(t, discovery.Err)
				assert.Contains(t, discovery.Err.Error(), "does not match the requested owned shell sandbox")
				assert.Contains(t, discovery.Err.Error(), "no mutation was attempted")
				assert.Equal(t, "sandbox-1", discovery.SandboxID)
				assert.Empty(t, client.callsByName("ListContainers"))

				err := executor.StartupEnsure(t.Context())
				require.Error(t, err)
				assert.Contains(t, err.Error(), "does not match the requested owned shell sandbox")
				assert.Zero(t, client.callCount("RunPodSandbox"))
				assert.Zero(t, client.callCount("CreateContainer"))
				assert.Zero(t, client.callCount("StartContainer"))
				assert.Zero(t, client.callCount("RemoveContainer"))
				assert.Zero(t, client.callCount("RemovePodSandbox"))
				assert.Empty(t, recorder.openCalls())
			})
		}
	})

	t.Run("list containers error is unavailable", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		executor.clock = func() time.Time { return now }
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceName)}, nil
		}
		client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
			return &runtimeapi.PodSandboxStatus{Id: "sandbox-1", State: runtimeapi.PodSandboxState_SANDBOX_READY}, nil
		}
		client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
			return nil, sentinel
		}
		discovery := executor.Discover(t.Context())
		assert.Equal(t, criStatusUnavailable, discovery.Status)
		assert.False(t, discovery.RecreationPending)
		require.Error(t, discovery.Err)
		assert.ErrorIs(t, discovery.Err, sentinel)
		assert.Equal(t, "sandbox-1", discovery.SandboxID)
	})

	t.Run("container status error and nil status are unavailable", func(t *testing.T) {
		for _, nilStatus := range []bool{false, true} {
			t.Run(fmt.Sprintf("nil=%t", nilStatus), func(t *testing.T) {
				effective := criLifecycleTestEffective(t, nil)
				client := &criLifecycleTestClient{}
				executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
				executor.clock = func() time.Time { return now }
				criLifecycleTestWireSingle(
					client,
					runtimeapi.PodSandboxState_SANDBOX_READY,
					[]*runtimeapi.Container{
						criLifecycleTestExpectedContainer("container-1", instanceName),
					},
				)
				client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
					if nilStatus {
						return nil, nil //nolint:nilnil // Simulate an RPC response carrying no status object.
					}
					return nil, sentinel
				}
				discovery := executor.Discover(t.Context())
				assert.Equal(t, criStatusUnavailable, discovery.Status)
				assert.False(t, discovery.RecreationPending)
				require.Error(t, discovery.Err)
				assert.Contains(t, discovery.Err.Error(), "CRI connect/discovery")
				if !nilStatus {
					assert.ErrorIs(t, discovery.Err, sentinel)
				}
				assert.Equal(t, "container-1", discovery.ContainerID)
				assert.Equal(t, "sandbox-1", discovery.SandboxID)
			})
		}
	})

	t.Run("container status identity mismatch or empty is unavailable without mutation", func(t *testing.T) {
		cases := []struct {
			name  string
			state runtimeapi.ContainerState
			id    string
		}{
			{name: "running mismatched id", state: runtimeapi.ContainerState_CONTAINER_RUNNING, id: "container-other"},
			{name: "running empty id", state: runtimeapi.ContainerState_CONTAINER_RUNNING, id: ""},
			{name: "exited other id", state: runtimeapi.ContainerState_CONTAINER_EXITED, id: "container-other"},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
					effective.CRI.ConflictPolicy = "Recreate"
				})
				client := &criLifecycleTestClient{}
				executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
				executor.clock = func() time.Time { return now }
				recorder := newCRILifecycleTestStreamRecorder()
				recorder.install(executor)
				client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
					return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceName)}, nil
				}
				client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
					return &runtimeapi.PodSandboxStatus{
						Id:       "sandbox-1",
						Metadata: criLifecycleTestSandboxMetadata(instanceName),
						State:    runtimeapi.PodSandboxState_SANDBOX_READY,
					}, nil
				}
				client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
					return []*runtimeapi.Container{criLifecycleTestExpectedContainer("container-1", instanceName)}, nil
				}
				client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
					return criLifecycleTestContainerStatus(
						tc.id,
						executor.model.ConfigHash(),
						tc.state,
						now.Add(-time.Minute),
					), nil
				}

				discovery := executor.Discover(t.Context())
				assert.Equal(t, criStatusUnavailable, discovery.Status)
				assert.False(t, discovery.RecreationPending)
				require.Error(t, discovery.Err)
				assert.Contains(t, discovery.Err.Error(), "does not match the expected workload container")
				assert.Contains(t, discovery.Err.Error(), "no mutation was attempted")
				assert.Equal(t, "container-1", discovery.ContainerID)
				assert.Equal(t, "sandbox-1", discovery.SandboxID)

				err := executor.StartupEnsure(t.Context())
				require.Error(t, err)
				assert.Contains(t, err.Error(), "does not match the expected workload container")
				assert.Zero(t, client.callCount("RunPodSandbox"))
				assert.Zero(t, client.callCount("CreateContainer"))
				assert.Zero(t, client.callCount("StartContainer"))
				assert.Zero(t, client.callCount("RemoveContainer"))
				assert.Zero(t, client.callCount("RemovePodSandbox"))
				assert.Zero(t, client.callCount("ImageStatus"))
				assert.Empty(t, recorder.openCalls())
			})
		}
	})

	t.Run("running container missing or unusable start timestamp is unavailable", func(t *testing.T) {
		for _, startedAt := range []time.Time{{}, time.Unix(0, -1)} {
			effective := criLifecycleTestEffective(t, nil)
			client := &criLifecycleTestClient{}
			executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
			executor.clock = func() time.Time { return now }
			criLifecycleTestWireSingle(
				client,
				runtimeapi.PodSandboxState_SANDBOX_READY,
				[]*runtimeapi.Container{
					criLifecycleTestExpectedContainer("container-1", instanceName),
				},
			)
			client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
				status := criLifecycleTestContainerStatus(
					"container-1",
					executor.model.ConfigHash(),
					runtimeapi.ContainerState_CONTAINER_RUNNING,
					startedAt,
				)
				status.StartedAt = startedAt.UnixNano()
				if startedAt.IsZero() {
					status.StartedAt = 0
				}
				return status, nil
			}
			discovery := executor.Discover(t.Context())
			assert.Equal(t, criStatusUnavailable, discovery.Status)
			assert.False(t, discovery.RecreationPending)
			require.Error(t, discovery.Err)
			assert.Contains(t, discovery.Err.Error(), "start timestamp")
			assert.Equal(t, "container-1", discovery.ContainerID)
		}
	})

	t.Run("multiple owned sandboxes conflict", func(t *testing.T) {
		for _, policy := range []string{"Error", "Recreate"} {
			t.Run(policy, func(t *testing.T) {
				effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
					effective.CRI.ConflictPolicy = policy
				})
				client := &criLifecycleTestClient{}
				executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
				executor.clock = func() time.Time { return now }
				client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
					return []*runtimeapi.PodSandbox{
						criLifecycleTestSandbox("sandbox-1", instanceName),
						criLifecycleTestSandbox("sandbox-2", instanceName),
					}, nil
				}
				discovery := executor.Discover(t.Context())
				assert.Equal(t, criStatusConflict, discovery.Status)
				assert.Equal(t, policy == "Recreate", discovery.RecreationPending)
				assert.Nil(t, discovery.Err)
				assert.Contains(t, discovery.Details, "duplicate")
				assert.Contains(t, discovery.Details, "sandbox-1")
				assert.Contains(t, discovery.Details, "sandbox-2")
				assert.Empty(t, discovery.SandboxID)
				assert.Empty(t, discovery.ContainerID)
				assert.Equal(t, []string{"ListPodSandboxes"}, client.methodNames())
			})
		}
	})

	conflictMembershipCases := []struct {
		name       string
		containers func() []*runtimeapi.Container
		check      func(*testing.T, criDiscovery)
	}{
		{
			name: "unexpected foreign container",
			containers: func() []*runtimeapi.Container {
				return []*runtimeapi.Container{
					criLifecycleTestExpectedContainer("container-1", instanceName),
					{Id: "foreign-1", PodSandboxId: "sandbox-1", Metadata: &runtimeapi.ContainerMetadata{Name: "other"}},
				}
			},
			check: func(t *testing.T, discovery criDiscovery) {
				assert.Contains(t, discovery.Details, "unexpected or foreign")
				assert.Equal(t, "container-1", discovery.ContainerID)
			},
		},
		{
			name: "wrong metadata name",
			containers: func() []*runtimeapi.Container {
				container := criLifecycleTestExpectedContainer("container-1", instanceName)
				container.Metadata.Name = "foreign"
				return []*runtimeapi.Container{container}
			},
			check: func(t *testing.T, discovery criDiscovery) {
				assert.Contains(t, discovery.Details, "unexpected or foreign")
				assert.Empty(t, discovery.ContainerID)
			},
		},
		{
			name: "wrong ownership label",
			containers: func() []*runtimeapi.Container {
				container := criLifecycleTestExpectedContainer("container-1", "other-instance")
				return []*runtimeapi.Container{container}
			},
			check: func(t *testing.T, discovery criDiscovery) {
				assert.Contains(t, discovery.Details, "unexpected or foreign")
			},
		},
		{
			name: "multiple expected containers",
			containers: func() []*runtimeapi.Container {
				return []*runtimeapi.Container{
					criLifecycleTestExpectedContainer("container-1", instanceName),
					criLifecycleTestExpectedContainer("container-2", instanceName),
				}
			},
			check: func(t *testing.T, discovery criDiscovery) {
				assert.Contains(t, discovery.Details, "multiple expected")
				assert.Empty(t, discovery.ContainerID)
			},
		},
	}

	for _, tc := range conflictMembershipCases {
		t.Run(tc.name, func(t *testing.T) {
			effective := criLifecycleTestEffective(t, nil)
			client := &criLifecycleTestClient{}
			executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
			executor.clock = func() time.Time { return now }
			criLifecycleTestWireSingle(
				client,
				runtimeapi.PodSandboxState_SANDBOX_READY,
				tc.containers(),
			)
			discovery := executor.Discover(t.Context())
			assert.Equal(t, criStatusConflict, discovery.Status)
			assert.False(t, discovery.RecreationPending)
			assert.Nil(t, discovery.Err)
			assert.Equal(t, "sandbox-1", discovery.SandboxID)
			assert.Empty(t, client.callsByName("ContainerStatus"))
			tc.check(t, discovery)
		})
	}
}

func TestCRIDiscoveryReadOnlyDoesNotProvisionOrMutate(t *testing.T) {
	base := t.TempDir()
	hostPath := filepath.Join(base, "missing-volume")
	effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
		effective.CRI.Volumes = []config.ShellVolume{{
			Name: "work",
			HostPath: config.ShellHostPath{
				Path: hostPath,
				Type: workloadHostPathTypeDirectoryOrCreate,
			},
		}}
		effective.CRI.VolumeMounts = []config.ShellVolumeMount{{
			Name:      "work",
			MountPath: "/work",
		}}
	})
	client := &criLifecycleTestClient{}
	executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")
	executor.verifiedContainerID = "verified-container"
	discovery := executor.Discover(t.Context())
	assert.Equal(t, criStatusMissing, discovery.Status)
	assert.True(t, discovery.RecreationPending)
	_, err := os.Stat(hostPath)
	assert.ErrorIs(t, err, os.ErrNotExist)
	assert.Equal(t, "verified-container", executor.verifiedContainerID)
	assert.Equal(t, []string{"ListPodSandboxes"}, client.methodNames())
}

func TestCRILifecycleConflictPolicyActions(t *testing.T) {
	const instanceName = "bot-123"

	t.Run("error policy does not prepare or mutate and reports conflict", func(t *testing.T) {
		hostPath := filepath.Join(t.TempDir(), "volume")
		effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.ConflictPolicy = "Error"
			effective.CRI.Volumes = []config.ShellVolume{{
				Name:     "work",
				HostPath: config.ShellHostPath{Path: hostPath, Type: workloadHostPathTypeDirectoryOrCreate},
			}}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "work", MountPath: "/work"}}
		})
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{
				criLifecycleTestSandbox("sandbox-1", instanceName),
				criLifecycleTestSandbox("sandbox-2", instanceName),
			}, nil
		}

		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "CRI conflict stage failed")
		assert.Contains(t, err.Error(), "Recreate")
		assert.Contains(t, err.Error(), "no resources were deleted or created")
		assert.Equal(t, []string{"ListPodSandboxes"}, client.methodNames())
		assert.Empty(t, recorder.openCalls())
		_, statErr := os.Stat(hostPath)
		assert.ErrorIs(t, statErr, os.ErrNotExist)
		executor.verified.Lock()
		assert.Empty(t, executor.verifiedContainerID)
		executor.verified.Unlock()
	})

	t.Run("recreate policy prepares image then removes all owned sandboxes and creates fresh workload", func(t *testing.T) {
		hostPath := filepath.Join(t.TempDir(), "volume")
		effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.ConflictPolicy = "Recreate"
			effective.CRI.Volumes = []config.ShellVolume{{
				Name:     "work",
				HostPath: config.ShellHostPath{Path: hostPath, Type: workloadHostPathTypeDirectoryOrCreate},
			}}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "work", MountPath: "/work"}}
		})
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{
				criLifecycleTestSandbox("sandbox-1", instanceName),
				criLifecycleTestSandbox("sandbox-2", instanceName),
				criLifecycleTestSandbox("sandbox-3", instanceName),
			}, nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			_, statErr := os.Stat(hostPath)
			assert.NoError(t, statErr)
			return &runtimeapi.Image{}, nil
		}
		client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
			return "sandbox-new", nil
		}
		client.createContainer = func(
			_ context.Context,
			sandboxID string,
			_ *runtimeapi.ContainerConfig,
			_ *runtimeapi.PodSandboxConfig,
		) (string, error) {
			assert.Equal(t, "sandbox-new", sandboxID)
			return "container-new", nil
		}

		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Equal(t, []string{
			"ListPodSandboxes",
			"ImageStatus",
			"RemovePodSandbox",
			"RemovePodSandbox",
			"RemovePodSandbox",
			"RunPodSandbox",
			"CreateContainer",
			"StartContainer",
		}, client.methodNames())
		removed := client.callsByName("RemovePodSandbox")
		require.Len(t, removed, 3)
		assert.Equal(t, "sandbox-1", removed[0].SandboxID)
		assert.Equal(t, "sandbox-2", removed[1].SandboxID)
		assert.Equal(t, "sandbox-3", removed[2].SandboxID)

		runCalls := client.callsByName("RunPodSandbox")
		createCalls := client.callsByName("CreateContainer")
		require.Len(t, runCalls, 1)
		require.Len(t, createCalls, 1)
		assert.NotNil(t, runCalls[0].RunSandboxConfig)
		assert.Same(t, runCalls[0].RunSandboxConfig, createCalls[0].SandboxConfig)
		assert.Equal(t, ownershipLabels(instanceName), runCalls[0].RunSandboxConfig.Labels)
		assert.NotNil(t, createCalls[0].ContainerConfig)
		assert.Equal(t, ownershipLabels(instanceName), createCalls[0].ContainerConfig.Labels)
		assert.Equal(t, executor.model.ConfigHash(), createCalls[0].ContainerConfig.Annotations[configHashAnnotationKey])

		startCalls := client.callsByName("StartContainer")
		require.Len(t, startCalls, 1)
		assert.Equal(t, "container-new", startCalls[0].ContainerID)
		opens := recorder.openCalls()
		require.Len(t, opens, 1)
		assert.Equal(t, "container-new", opens[0].ContainerID)
		assert.Equal(t, "true", opens[0].command())
		executor.verified.Lock()
		assert.Equal(t, "container-new", executor.verifiedContainerID)
		executor.verified.Unlock()
		assert.Zero(t, client.callCount("RemoveContainer"))
		assert.Zero(t, client.callCount("PullImage"))
	})

	t.Run("recreate policy removes single sandbox containing foreign member", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.ConflictPolicy = "Recreate"
		})
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		criLifecycleTestWireSingle(
			client,
			runtimeapi.PodSandboxState_SANDBOX_READY,
			[]*runtimeapi.Container{
				criLifecycleTestExpectedContainer("container-1", instanceName),
				{Id: "foreign-1", PodSandboxId: "sandbox-1", Metadata: &runtimeapi.ContainerMetadata{Name: "other"}},
			},
		)
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
			return "sandbox-new", nil
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			return "container-new", nil
		}

		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Equal(t, []string{
			"ListPodSandboxes",
			"PodSandboxStatus",
			"ListContainers",
			"ImageStatus",
			"RemovePodSandbox",
			"RunPodSandbox",
			"CreateContainer",
			"StartContainer",
		}, client.methodNames())
		removed := client.callsByName("RemovePodSandbox")
		require.Len(t, removed, 1)
		assert.Equal(t, "sandbox-1", removed[0].SandboxID)
		assert.Equal(t, "container-new", recorder.openCalls()[0].ContainerID)
	})

	t.Run("conflict removal failure creates nothing and next call rediscovers", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.ConflictPolicy = "Recreate"
		})
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		conflicted := true
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			if !conflicted {
				return nil, nil
			}
			return []*runtimeapi.PodSandbox{
				criLifecycleTestSandbox("sandbox-1", instanceName),
				criLifecycleTestSandbox("sandbox-2", instanceName),
			}, nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		removeErr := errors.New("sandbox remove failed")
		client.removePodSandbox = func(_ context.Context, id string) error {
			if id == "sandbox-2" {
				return removeErr
			}
			return nil
		}
		client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
			return "sandbox-new", nil
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			return "container-new", nil
		}

		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "CRI conflict cleanup stage failed")
		assert.Contains(t, err.Error(), "rediscover")
		assert.ErrorIs(t, err, removeErr)
		assert.Equal(t, 1, client.callCount("ListPodSandboxes"))
		assert.Equal(t, 2, client.callCount("RemovePodSandbox"))
		assert.Zero(t, client.callCount("RunPodSandbox"))
		assert.Zero(t, client.callCount("CreateContainer"))
		assert.Zero(t, client.callCount("StartContainer"))
		assert.Empty(t, recorder.openCalls())

		conflicted = false
		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
		assert.Equal(t, 1, client.callCount("RunPodSandbox"))
		assert.Equal(t, 1, client.callCount("CreateContainer"))
		assert.Equal(t, 1, client.callCount("StartContainer"))
	})
}

func TestCRILifecycleRecoveryTransitions(t *testing.T) {
	const instanceName = "bot-123"
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)

	t.Run("missing creates fresh sandbox and workload after provisioning", func(t *testing.T) {
		hostPath := filepath.Join(t.TempDir(), "volume")
		effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.Volumes = []config.ShellVolume{{
				Name:     "work",
				HostPath: config.ShellHostPath{Path: hostPath, Type: workloadHostPathTypeDirectoryOrCreate},
			}}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "work", MountPath: "/work"}}
		})
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return nil, nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			_, statErr := os.Stat(hostPath)
			assert.NoError(t, statErr)
			return &runtimeapi.Image{}, nil
		}
		client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
			return "sandbox-new", nil
		}
		client.createContainer = func(
			_ context.Context,
			sandboxID string,
			_ *runtimeapi.ContainerConfig,
			_ *runtimeapi.PodSandboxConfig,
		) (string, error) {
			assert.Equal(t, "sandbox-new", sandboxID)
			return "container-new", nil
		}

		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Equal(t, []string{
			"ListPodSandboxes",
			"ImageStatus",
			"RunPodSandbox",
			"CreateContainer",
			"StartContainer",
		}, client.methodNames())
		runCalls := client.callsByName("RunPodSandbox")
		createCalls := client.callsByName("CreateContainer")
		require.Len(t, runCalls, 1)
		require.Len(t, createCalls, 1)
		assert.Same(t, runCalls[0].RunSandboxConfig, createCalls[0].SandboxConfig)
		require.NotNil(t, runCalls[0].RunSandboxConfig)
		require.NotNil(t, runCalls[0].RunSandboxConfig.Metadata)
		assert.Equal(t, fmt.Sprintf("%s%s", workloadSandboxNamePrefix, instanceName), runCalls[0].RunSandboxConfig.Metadata.Name)
		assert.Equal(t, workloadNamespace, runCalls[0].RunSandboxConfig.Metadata.Namespace)
		assert.Equal(t, uint32(workloadMetadataAttempt), runCalls[0].RunSandboxConfig.Metadata.Attempt)
		assert.Regexp(t, workloadTestUIDPattern, runCalls[0].RunSandboxConfig.Metadata.Uid)
		assert.Equal(t, runCalls[0].RunSandboxConfig.Metadata.Uid, createCalls[0].SandboxConfig.Metadata.Uid)
		assert.Equal(t, "sandbox-new", createCalls[0].SandboxID)
		assert.Equal(t, "container-new", client.callsByName("StartContainer")[0].ContainerID)
		opens := recorder.openCalls()
		require.Len(t, opens, 1)
		assert.Equal(t, "container-new", opens[0].ContainerID)
		assert.Equal(t, "true", opens[0].command())
		executor.verified.Lock()
		assert.Equal(t, "container-new", executor.verifiedContainerID)
		executor.verified.Unlock()
		assert.Zero(t, client.callCount("RemovePodSandbox"))
		assert.Zero(t, client.callCount("RemoveContainer"))
		assert.Zero(t, client.callCount("PullImage"))
	})

	t.Run("ready sandbox missing workload creates workload only", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		criLifecycleTestWireSingle(
			client,
			runtimeapi.PodSandboxState_SANDBOX_READY,
			nil,
		)
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			return "container-new", nil
		}

		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Equal(t, []string{
			"ListPodSandboxes",
			"PodSandboxStatus",
			"ListContainers",
			"ImageStatus",
			"CreateContainer",
			"StartContainer",
		}, client.methodNames())
		createCalls := client.callsByName("CreateContainer")
		require.Len(t, createCalls, 1)
		assert.Equal(t, "sandbox-1", createCalls[0].SandboxID)
		assert.NotNil(t, createCalls[0].SandboxConfig)
		expectedMetadata := criLifecycleTestSandboxMetadata(instanceName)
		assert.Equal(t, expectedMetadata, createCalls[0].SandboxConfig.Metadata)
		assert.Equal(t, ownershipLabels(instanceName), createCalls[0].SandboxConfig.Labels)
		assert.Equal(t, expectedMetadata.Uid, createCalls[0].SandboxConfig.Metadata.Uid)
		require.NotNil(t, createCalls[0].SandboxConfig.Linux)
		require.NotNil(t, createCalls[0].SandboxConfig.Linux.SecurityContext)
		require.NotNil(t, createCalls[0].SandboxConfig.Linux.SecurityContext.NamespaceOptions)
		assert.Equal(t, runtimeapi.NamespaceMode_POD, createCalls[0].SandboxConfig.Linux.SecurityContext.NamespaceOptions.Network)
		assert.Equal(t, ownershipLabels(instanceName), createCalls[0].ContainerConfig.Labels)
		assert.Equal(t, executor.model.ConfigHash(), createCalls[0].ContainerConfig.Annotations[configHashAnnotationKey])
		assert.Zero(t, client.callCount("RunPodSandbox"))
		assert.Zero(t, client.callCount("RemovePodSandbox"))
		assert.Zero(t, client.callCount("RemoveContainer"))
		require.Len(t, recorder.openCalls(), 1)
		assert.Equal(t, "container-new", recorder.openCalls()[0].ContainerID)
	})

	t.Run("unready sandbox replaces sandbox and workload", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		criLifecycleTestWireSingle(
			client,
			runtimeapi.PodSandboxState_SANDBOX_NOTREADY,
			[]*runtimeapi.Container{
				criLifecycleTestExpectedContainer("container-old", instanceName),
			},
		)
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
			return "sandbox-new", nil
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			return "container-new", nil
		}

		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Equal(t, []string{
			"ListPodSandboxes",
			"PodSandboxStatus",
			"ListContainers",
			"ImageStatus",
			"RemovePodSandbox",
			"RunPodSandbox",
			"CreateContainer",
			"StartContainer",
		}, client.methodNames())
		assert.Equal(t, "sandbox-1", client.callsByName("RemovePodSandbox")[0].SandboxID)
		assert.Zero(t, client.callCount("ContainerStatus"))
		assert.Zero(t, client.callCount("RemoveContainer"))
		require.Len(t, recorder.openCalls(), 1)
		assert.Equal(t, "container-new", recorder.openCalls()[0].ContainerID)
		executor.verified.Lock()
		assert.Equal(t, "container-new", executor.verifiedContainerID)
		executor.verified.Unlock()
	})

	recreateCases := []struct {
		name      string
		effective func(*config.ShellEffective)
		state     runtimeapi.ContainerState
		hash      func(*criExecutor) string
		started   func(time.Time) time.Time
	}{
		{
			name:    "stopped created container recreates in same ready sandbox",
			state:   runtimeapi.ContainerState_CONTAINER_CREATED,
			hash:    func(executor *criExecutor) string { return executor.model.ConfigHash() },
			started: func(now time.Time) time.Time { return now.Add(-time.Minute) },
		},
		{
			name:    "stopped exited container recreates in same ready sandbox",
			state:   runtimeapi.ContainerState_CONTAINER_EXITED,
			hash:    func(executor *criExecutor) string { return executor.model.ConfigHash() },
			started: func(now time.Time) time.Time { return now.Add(-time.Minute) },
		},
		{
			name:    "outdated container recreates in same ready sandbox",
			state:   runtimeapi.ContainerState_CONTAINER_RUNNING,
			hash:    func(*criExecutor) string { return "sha256:stale" },
			started: func(now time.Time) time.Time { return now.Add(-time.Minute) },
		},
		{
			name: "expired container recreates in same ready sandbox",
			effective: func(effective *config.ShellEffective) {
				effective.CRI.Lifetime = 10 * time.Second
			},
			state:   runtimeapi.ContainerState_CONTAINER_RUNNING,
			hash:    func(executor *criExecutor) string { return executor.model.ConfigHash() },
			started: func(now time.Time) time.Time { return now.Add(-10 * time.Second) },
		},
	}

	for _, tc := range recreateCases {
		t.Run(tc.name, func(t *testing.T) {
			effective := criLifecycleTestEffective(t, tc.effective)
			client := &criLifecycleTestClient{}
			executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
			executor.clock = func() time.Time { return now }
			executor.verifiedContainerID = "container-1"
			recorder := newCRILifecycleTestStreamRecorder()
			recorder.install(executor)
			criLifecycleTestWireSingle(
				client,
				runtimeapi.PodSandboxState_SANDBOX_READY,
				[]*runtimeapi.Container{
					criLifecycleTestExpectedContainer("container-1", instanceName),
				},
			)
			client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
				return &runtimeapi.Image{}, nil
			}
			client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
				return criLifecycleTestContainerStatus(
					"container-1",
					tc.hash(executor),
					tc.state,
					tc.started(now),
				), nil
			}
			client.createContainer = func(
				context.Context,
				string,
				*runtimeapi.ContainerConfig,
				*runtimeapi.PodSandboxConfig,
			) (string, error) {
				return "container-new", nil
			}

			var logs *observer.ObservedLogs
			if tc.effective != nil {
				logs = criLifecycleTestCaptureLogs(t)
			}
			require.NoError(t, executor.StartupEnsure(t.Context()))
			assert.Equal(t, []string{
				"ListPodSandboxes",
				"PodSandboxStatus",
				"ListContainers",
				"ContainerStatus",
				"ImageStatus",
				"RemoveContainer",
				"CreateContainer",
				"StartContainer",
			}, client.methodNames())
			assert.Equal(t, "container-1", client.callsByName("RemoveContainer")[0].ContainerID)
			createCalls := client.callsByName("CreateContainer")
			require.Len(t, createCalls, 1)
			assert.Equal(t, "sandbox-1", createCalls[0].SandboxID)
			require.NotNil(t, createCalls[0].SandboxConfig)
			assert.Equal(t, criLifecycleTestSandboxMetadata(instanceName), createCalls[0].SandboxConfig.Metadata)
			assert.Equal(t, ownershipLabels(instanceName), createCalls[0].SandboxConfig.Labels)
			assert.Equal(t, "container-new", client.callsByName("StartContainer")[0].ContainerID)
			require.Len(t, recorder.openCalls(), 1)
			assert.Equal(t, "container-new", recorder.openCalls()[0].ContainerID)
			executor.verified.Lock()
			assert.Equal(t, "container-new", executor.verifiedContainerID)
			executor.verified.Unlock()
			assert.Zero(t, client.callCount("RemovePodSandbox"))
			assert.Zero(t, client.callCount("RunPodSandbox"))
			assert.Zero(t, client.callCount("PullImage"))
			if logs != nil {
				assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "recovery", "expired"))
				assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "recovery", "removed"))
				assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "recovery", "recreated"))
				assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "startup", "success"))
			}
		})
	}

	t.Run("recovery reuses original RunPodSandbox UID from listed sandbox metadata", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		executor.clock = func() time.Time { return now }
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		var stateMu sync.Mutex
		var originalCfg *runtimeapi.PodSandboxConfig
		discoverExisting := false
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			stateMu.Lock()
			existing := discoverExisting
			cfg := originalCfg
			stateMu.Unlock()
			if !existing {
				return nil, nil
			}
			return []*runtimeapi.PodSandbox{{
				Id:          "sandbox-orig",
				Metadata:    cfg.Metadata,
				Labels:      ownershipLabels(instanceName),
				Annotations: map[string]string{sandboxSeccompKey: "RuntimeDefault"},
			}}, nil
		}
		client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
			return &runtimeapi.PodSandboxStatus{
				Id:    "sandbox-orig",
				State: runtimeapi.PodSandboxState_SANDBOX_READY,
			}, nil
		}
		client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
			container := criLifecycleTestExpectedContainer("container-orig", instanceName)
			container.PodSandboxId = "sandbox-orig"
			return []*runtimeapi.Container{container}, nil
		}
		client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
			return criLifecycleTestContainerStatus(
				id,
				executor.model.ConfigHash(),
				runtimeapi.ContainerState_CONTAINER_EXITED,
				now.Add(-time.Minute),
			), nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		client.runPodSandbox = func(_ context.Context, cfg *runtimeapi.PodSandboxConfig) (string, error) {
			stateMu.Lock()
			originalCfg = cfg
			stateMu.Unlock()
			return "sandbox-orig", nil
		}
		client.createContainer = func(
			_ context.Context,
			sandboxID string,
			_ *runtimeapi.ContainerConfig,
			_ *runtimeapi.PodSandboxConfig,
		) (string, error) {
			stateMu.Lock()
			first := originalCfg != nil && client.callCount("CreateContainer") <= 1
			stateMu.Unlock()
			if first {
				return "container-orig", nil
			}
			assert.Equal(t, "sandbox-orig", sandboxID)
			return "container-new", nil
		}

		require.NoError(t, executor.StartupEnsure(t.Context()))
		stateMu.Lock()
		originalCfgSnapshot := originalCfg
		discoverExisting = true
		stateMu.Unlock()
		require.NotNil(t, originalCfgSnapshot)
		require.NotNil(t, originalCfgSnapshot.Metadata)
		originalUID := originalCfgSnapshot.Metadata.Uid
		require.NotEmpty(t, originalUID)

		require.NoError(t, executor.StartupEnsure(t.Context()))
		runCalls := client.callsByName("RunPodSandbox")
		require.Len(t, runCalls, 1)
		createCalls := client.callsByName("CreateContainer")
		require.Len(t, createCalls, 2)
		assert.Same(t, runCalls[0].RunSandboxConfig, createCalls[0].SandboxConfig)
		require.NotNil(t, createCalls[1].SandboxConfig)
		require.NotNil(t, createCalls[1].SandboxConfig.Metadata)
		assert.Equal(t, originalUID, createCalls[1].SandboxConfig.Metadata.Uid)
		assert.Equal(t, originalCfgSnapshot.Metadata, createCalls[1].SandboxConfig.Metadata)
		assert.Equal(t, ownershipLabels(instanceName), createCalls[1].SandboxConfig.Labels)
		require.NotNil(t, createCalls[1].SandboxConfig.Linux)
		require.NotNil(t, createCalls[1].SandboxConfig.Linux.SecurityContext)
		require.NotNil(t, createCalls[1].SandboxConfig.Linux.SecurityContext.NamespaceOptions)
		assert.Equal(t, runtimeapi.NamespaceMode_POD, createCalls[1].SandboxConfig.Linux.SecurityContext.NamespaceOptions.Network)
		assert.Equal(t, []string{"container-orig"}, func() []string {
			out := make([]string, 0)
			for _, call := range client.callsByName("RemoveContainer") {
				out = append(out, call.ContainerID)
			}
			return out
		}())
		assert.Equal(t, "container-new", client.callsByName("StartContainer")[1].ContainerID)
		executor.verified.Lock()
		assert.Equal(t, "container-new", executor.verifiedContainerID)
		executor.verified.Unlock()
	})

	t.Run("matching status and listed sandbox metadata is preserved", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		executor.clock = func() time.Time { return now }
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		statusMetadata := criLifecycleTestSandboxMetadata(instanceName)
		listedMetadata := criLifecycleTestSandboxMetadata(instanceName)
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{{
				Id:          "sandbox-1",
				Metadata:    listedMetadata,
				Labels:      ownershipLabels(instanceName),
				Annotations: map[string]string{sandboxSeccompKey: "RuntimeDefault"},
			}}, nil
		}
		client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
			return &runtimeapi.PodSandboxStatus{
				Id:       "sandbox-1",
				Metadata: statusMetadata,
				State:    runtimeapi.PodSandboxState_SANDBOX_READY,
			}, nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			return "container-new", nil
		}

		require.NoError(t, executor.StartupEnsure(t.Context()))
		createCalls := client.callsByName("CreateContainer")
		require.Len(t, createCalls, 1)
		require.NotNil(t, createCalls[0].SandboxConfig)
		assert.Equal(t, statusMetadata, createCalls[0].SandboxConfig.Metadata)
		assert.Equal(t, statusMetadata.Uid, createCalls[0].SandboxConfig.Metadata.Uid)
	})

	t.Run("conflicting status and listed sandbox metadata rejects without mutation", func(t *testing.T) {
		cases := []struct {
			name   string
			mutate func(*runtimeapi.PodSandboxMetadata)
		}{
			{
				name: "uid",
				mutate: func(metadata *runtimeapi.PodSandboxMetadata) {
					metadata.Uid = "listed-uid-0123456789abcdef01234567"
				},
			},
			{
				name: "name",
				mutate: func(metadata *runtimeapi.PodSandboxMetadata) {
					metadata.Name = "listed-other-name"
				},
			},
			{
				name: "namespace",
				mutate: func(metadata *runtimeapi.PodSandboxMetadata) {
					metadata.Namespace = "listed-other-namespace"
				},
			},
			{
				name: "attempt",
				mutate: func(metadata *runtimeapi.PodSandboxMetadata) {
					metadata.Attempt++
				},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
					effective.CRI.ConflictPolicy = "Recreate"
				})
				client := &criLifecycleTestClient{}
				executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
				executor.clock = func() time.Time { return now }
				recorder := newCRILifecycleTestStreamRecorder()
				recorder.install(executor)
				statusMetadata := criLifecycleTestSandboxMetadata(instanceName)
				listedMetadata := criLifecycleTestSandboxMetadata(instanceName)
				tc.mutate(listedMetadata)
				client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
					return []*runtimeapi.PodSandbox{{
						Id:          "sandbox-1",
						Metadata:    listedMetadata,
						Labels:      ownershipLabels(instanceName),
						Annotations: map[string]string{sandboxSeccompKey: "RuntimeDefault"},
					}}, nil
				}
				client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
					return &runtimeapi.PodSandboxStatus{
						Id:       "sandbox-1",
						Metadata: statusMetadata,
						State:    runtimeapi.PodSandboxState_SANDBOX_READY,
					}, nil
				}

				discovery := executor.Discover(t.Context())
				assert.Equal(t, criStatusUnavailable, discovery.Status)
				assert.False(t, discovery.RecreationPending)
				require.Error(t, discovery.Err)
				assert.Contains(t, discovery.Err.Error(), "conflicting immutable sandbox metadata")
				assert.Contains(t, discovery.Err.Error(), "no mutation was attempted")
				assert.Equal(t, "sandbox-1", discovery.SandboxID)
				assert.Empty(t, client.callsByName("ListContainers"))

				err := executor.StartupEnsure(t.Context())
				require.Error(t, err)
				assert.Contains(t, err.Error(), "conflicting immutable sandbox metadata")
				assert.Zero(t, client.callCount("RunPodSandbox"))
				assert.Zero(t, client.callCount("CreateContainer"))
				assert.Zero(t, client.callCount("StartContainer"))
				assert.Zero(t, client.callCount("RemoveContainer"))
				assert.Zero(t, client.callCount("RemovePodSandbox"))
				assert.Empty(t, recorder.openCalls())
			})
		}
	})

	t.Run("missing sandbox metadata blocks reuse without mutation", func(t *testing.T) {
		cases := []struct {
			name            string
			effective       func(*config.ShellEffective)
			containers      func() []*runtimeapi.Container
			containerStatus func(*criExecutor) *runtimeapi.ContainerStatus
		}{
			{
				name:       "ready sandbox missing workload container",
				containers: func() []*runtimeapi.Container { return nil },
			},
			{
				name: "stopped container",
				containers: func() []*runtimeapi.Container {
					return []*runtimeapi.Container{criLifecycleTestExpectedContainer("container-1", instanceName)}
				},
				containerStatus: func(executor *criExecutor) *runtimeapi.ContainerStatus {
					return criLifecycleTestContainerStatus(
						"container-1",
						executor.model.ConfigHash(),
						runtimeapi.ContainerState_CONTAINER_EXITED,
						now.Add(-time.Minute),
					)
				},
			},
			{
				name: "outdated container",
				containers: func() []*runtimeapi.Container {
					return []*runtimeapi.Container{criLifecycleTestExpectedContainer("container-1", instanceName)}
				},
				containerStatus: func(executor *criExecutor) *runtimeapi.ContainerStatus {
					return criLifecycleTestContainerStatus(
						"container-1",
						"sha256:stale",
						runtimeapi.ContainerState_CONTAINER_RUNNING,
						now.Add(-time.Minute),
					)
				},
			},
			{
				name: "expired container",
				effective: func(effective *config.ShellEffective) {
					effective.CRI.Lifetime = 10 * time.Second
				},
				containers: func() []*runtimeapi.Container {
					return []*runtimeapi.Container{criLifecycleTestExpectedContainer("container-1", instanceName)}
				},
				containerStatus: func(executor *criExecutor) *runtimeapi.ContainerStatus {
					return criLifecycleTestContainerStatus(
						"container-1",
						executor.model.ConfigHash(),
						runtimeapi.ContainerState_CONTAINER_RUNNING,
						now.Add(-10*time.Second),
					)
				},
			},
			{
				name: "empty UID metadata",
				containers: func() []*runtimeapi.Container {
					return nil
				},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				effective := criLifecycleTestEffective(t, tc.effective)
				client := &criLifecycleTestClient{}
				executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
				executor.clock = func() time.Time { return now }
				recorder := newCRILifecycleTestStreamRecorder()
				recorder.install(executor)
				client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
					sandbox := &runtimeapi.PodSandbox{
						Id:          "sandbox-1",
						Labels:      ownershipLabels(instanceName),
						Annotations: map[string]string{sandboxSeccompKey: "RuntimeDefault"},
					}
					if tc.name == "empty UID metadata" {
						sandbox.Metadata = &runtimeapi.PodSandboxMetadata{Name: "shell-bot-123"}
					}
					return []*runtimeapi.PodSandbox{sandbox}, nil
				}
				client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
					return &runtimeapi.PodSandboxStatus{
						Id:    "sandbox-1",
						State: runtimeapi.PodSandboxState_SANDBOX_READY,
					}, nil
				}
				client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
					return tc.containers(), nil
				}
				if tc.containerStatus != nil {
					client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
						return tc.containerStatus(executor), nil
					}
				}

				discovery := executor.Discover(t.Context())
				assert.Equal(t, criStatusUnavailable, discovery.Status)
				assert.False(t, discovery.RecreationPending)
				require.Error(t, discovery.Err)
				assert.Contains(t, discovery.Err.Error(), "metadata or UID")
				assert.Contains(t, discovery.Err.Error(), "no mutation was attempted")

				err := executor.StartupEnsure(t.Context())
				require.Error(t, err)
				assert.Contains(t, err.Error(), "metadata or UID")
				assert.Contains(t, err.Error(), "no mutation was attempted")
				assert.Zero(t, client.callCount("RunPodSandbox"))
				assert.Zero(t, client.callCount("CreateContainer"))
				assert.Zero(t, client.callCount("StartContainer"))
				assert.Zero(t, client.callCount("RemoveContainer"))
				assert.Zero(t, client.callCount("RemovePodSandbox"))
				assert.Empty(t, recorder.openCalls())
			})
		}
	})

	t.Run("running unverified probes then verified skips probe", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		executor.clock = func() time.Time { return now }
		logs := criLifecycleTestCaptureLogs(t)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		criLifecycleTestWireRunning(client, executor, instanceName, now.Add(-time.Minute))

		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Equal(t, []string{
			"ListPodSandboxes",
			"PodSandboxStatus",
			"ListContainers",
			"ContainerStatus",
		}, client.methodNames())
		require.Len(t, recorder.openCalls(), 1)
		assert.Equal(t, "container-1", recorder.openCalls()[0].ContainerID)
		assert.Equal(t, "true", recorder.openCalls()[0].command())
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "probe", "success"))
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "startup", "success"))

		openBefore := len(recorder.openCalls())
		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Len(t, recorder.openCalls(), openBefore)
		assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
		assert.Zero(t, client.callCount("ImageStatus"))
		assert.Zero(t, client.callCount("PullImage"))
		assert.Zero(t, client.callCount("RemovePodSandbox"))
		assert.Zero(t, client.callCount("RemoveContainer"))
		assert.Zero(t, client.callCount("RunPodSandbox"))
		assert.Zero(t, client.callCount("CreateContainer"))
		assert.Zero(t, client.callCount("StartContainer"))
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "probe", "skipped"))
	})

	t.Run("image failure leaves existing resources untouched and retry rediscovers", func(t *testing.T) {
		hostPath := filepath.Join(t.TempDir(), "volume")
		effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.Volumes = []config.ShellVolume{{
				Name:     "work",
				HostPath: config.ShellHostPath{Path: hostPath, Type: workloadHostPathTypeDirectoryOrCreate},
			}}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "work", MountPath: "/work"}}
		})
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		executor.clock = func() time.Time { return now }
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		criLifecycleTestWireSingle(
			client,
			runtimeapi.PodSandboxState_SANDBOX_READY,
			[]*runtimeapi.Container{
				criLifecycleTestExpectedContainer("container-1", instanceName),
			},
		)
		client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
			return criLifecycleTestContainerStatus(
				"container-1",
				executor.model.ConfigHash(),
				runtimeapi.ContainerState_CONTAINER_EXITED,
				now.Add(-time.Minute),
			), nil
		}
		imageErr := errors.New("image pull denied")
		imagePresent := false
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			_, statErr := os.Stat(hostPath)
			assert.NoError(t, statErr)
			if !imagePresent {
				return nil, nil //nolint:nilnil // Simulate an image status response reporting an absent image.
			}
			return &runtimeapi.Image{}, nil
		}
		client.pullImage = func(context.Context, string) (string, error) {
			return "", imageErr
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			return "container-new", nil
		}

		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "CRI image stage failed")
		assert.Contains(t, err.Error(), "existing workload resources were left untouched")
		assert.ErrorIs(t, err, imageErr)
		assert.Equal(t, []string{
			"ListPodSandboxes",
			"PodSandboxStatus",
			"ListContainers",
			"ContainerStatus",
			"ImageStatus",
			"PullImage",
		}, client.methodNames())
		assert.Zero(t, client.callCount("RemoveContainer"))
		assert.Zero(t, client.callCount("CreateContainer"))
		assert.Zero(t, client.callCount("StartContainer"))
		assert.Empty(t, recorder.openCalls())

		imagePresent = true
		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
		assert.Equal(t, 1, client.callCount("RemoveContainer"))
		assert.Equal(t, 1, client.callCount("CreateContainer"))
		assert.Equal(t, 1, client.callCount("StartContainer"))
		require.Len(t, recorder.openCalls(), 1)
		assert.Equal(t, "container-new", recorder.openCalls()[0].ContainerID)
	})

	t.Run("provision failure precedes image and destructive calls", func(t *testing.T) {
		hostPath := filepath.Join(t.TempDir(), "not-created-yet")
		effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.Volumes = []config.ShellVolume{{
				Name:     "work",
				HostPath: config.ShellHostPath{Path: hostPath, Type: workloadHostPathTypeDirectory},
			}}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "work", MountPath: "/work"}}
		})
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		executor.clock = func() time.Time { return now }
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		criLifecycleTestWireSingle(
			client,
			runtimeapi.PodSandboxState_SANDBOX_READY,
			[]*runtimeapi.Container{
				criLifecycleTestExpectedContainer("container-1", instanceName),
			},
		)
		client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
			return criLifecycleTestContainerStatus(
				"container-1",
				executor.model.ConfigHash(),
				runtimeapi.ContainerState_CONTAINER_EXITED,
				now.Add(-time.Minute),
			), nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			return "container-new", nil
		}

		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "provisioning mounted volume host paths")
		assert.Contains(t, err.Error(), "no destructive or creation RPCs were attempted")
		assert.Equal(t, []string{
			"ListPodSandboxes",
			"PodSandboxStatus",
			"ListContainers",
			"ContainerStatus",
		}, client.methodNames())
		assert.Empty(t, recorder.openCalls())

		require.NoError(t, os.MkdirAll(hostPath, 0o755))
		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
		assert.Equal(t, 1, client.callCount("ImageStatus"))
		assert.Equal(t, 1, client.callCount("RemoveContainer"))
		assert.Equal(t, 1, client.callCount("CreateContainer"))
		assert.Equal(t, 1, client.callCount("StartContainer"))
	})

	t.Run("unavailable discovery clears verified and next call recovers", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		executor.clock = func() time.Time { return now }
		executor.verifiedContainerID = "old-container"
		discoveryErr := errors.New("list sandboxes unavailable")
		failing := true
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			if failing {
				return nil, discoveryErr
			}
			return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceName)}, nil
		}
		client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
			return &runtimeapi.PodSandboxStatus{Id: "sandbox-1", State: runtimeapi.PodSandboxState_SANDBOX_READY}, nil
		}
		client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
			return []*runtimeapi.Container{criLifecycleTestExpectedContainer("container-1", instanceName)}, nil
		}
		client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
			return criLifecycleTestContainerStatus(
				"container-1",
				executor.model.ConfigHash(),
				runtimeapi.ContainerState_CONTAINER_RUNNING,
				now.Add(-time.Minute),
			), nil
		}
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)

		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.ErrorIs(t, err, discoveryErr)
		assert.Contains(t, err.Error(), "shell.cri.runtimeEndpoint")
		assert.Contains(t, err.Error(), "adapter")
		assert.Contains(t, err.Error(), "retry")
		assert.Equal(t, []string{"ListPodSandboxes"}, client.methodNames())
		assert.Empty(t, recorder.openCalls())
		executor.verified.Lock()
		assert.Empty(t, executor.verifiedContainerID)
		executor.verified.Unlock()

		failing = false
		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
		require.Len(t, recorder.openCalls(), 1)
		assert.Equal(t, "container-1", recorder.openCalls()[0].ContainerID)
		executor.verified.Lock()
		assert.Equal(t, "container-1", executor.verifiedContainerID)
		executor.verified.Unlock()
	})
}

func TestCRILifecyclePartialFailuresDoNotCleanUpSpeculatively(t *testing.T) {
	const instanceName = "bot-123"
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
	sentinel := errors.New("injected rpc failure")

	type failureCase struct {
		name        string
		effective   func(*config.ShellEffective)
		configure   func(client *criLifecycleTestClient, executor *criExecutor, fail func() bool)
		failActive  func() bool
		errorSubstr string
		assertFirst func(t *testing.T, names []string, client *criLifecycleTestClient)
	}

	cases := []failureCase{
		{
			name: "run pod sandbox error",
			configure: func(client *criLifecycleTestClient, _ *criExecutor, fail func() bool) {
				client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
					return nil, nil
				}
				client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
					return &runtimeapi.Image{}, nil
				}
				client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
					if fail() {
						return "", sentinel
					}
					return "sandbox-new", nil
				}
			},
			errorSubstr: "CRI sandbox stage failed while creating the pod sandbox",
			assertFirst: func(t *testing.T, names []string, client *criLifecycleTestClient) {
				assert.Equal(t, []string{"ListPodSandboxes", "ImageStatus", "RunPodSandbox"}, names)
				assert.Zero(t, client.callCount("CreateContainer"))
				assert.Zero(t, client.callCount("StartContainer"))
				assert.Zero(t, client.callCount("RemovePodSandbox"))
			},
		},
		{
			name: "create container error",
			configure: func(client *criLifecycleTestClient, _ *criExecutor, fail func() bool) {
				client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
					return nil, nil
				}
				client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
					return &runtimeapi.Image{}, nil
				}
				client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
					return "sandbox-new", nil
				}
				client.createContainer = func(
					context.Context,
					string,
					*runtimeapi.ContainerConfig,
					*runtimeapi.PodSandboxConfig,
				) (string, error) {
					if fail() {
						return "", sentinel
					}
					return "container-new", nil
				}
			},
			errorSubstr: "CRI workload stage failed while creating the workload container",
			assertFirst: func(t *testing.T, names []string, client *criLifecycleTestClient) {
				assert.Equal(t, []string{
					"ListPodSandboxes",
					"ImageStatus",
					"RunPodSandbox",
					"CreateContainer",
				}, names)
				assert.Zero(t, client.callCount("StartContainer"))
				assert.Zero(t, client.callCount("RemovePodSandbox"))
				assert.Zero(t, client.callCount("RemoveContainer"))
			},
		},
		{
			name: "start container error",
			configure: func(client *criLifecycleTestClient, _ *criExecutor, fail func() bool) {
				client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
					return nil, nil
				}
				client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
					return &runtimeapi.Image{}, nil
				}
				client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
					return "sandbox-new", nil
				}
				client.createContainer = func(
					context.Context,
					string,
					*runtimeapi.ContainerConfig,
					*runtimeapi.PodSandboxConfig,
				) (string, error) {
					return "container-new", nil
				}
				client.startContainer = func(context.Context, string) error {
					if fail() {
						return sentinel
					}
					return nil
				}
			},
			errorSubstr: "CRI workload stage failed while starting the workload container",
			assertFirst: func(t *testing.T, names []string, client *criLifecycleTestClient) {
				assert.Equal(t, []string{
					"ListPodSandboxes",
					"ImageStatus",
					"RunPodSandbox",
					"CreateContainer",
					"StartContainer",
				}, names)
				assert.Zero(t, client.callCount("RemovePodSandbox"))
				assert.Zero(t, client.callCount("RemoveContainer"))
			},
		},
		{
			name: "remove workload container error",
			configure: func(client *criLifecycleTestClient, executor *criExecutor, fail func() bool) {
				criLifecycleTestWireSingle(
					client,
					runtimeapi.PodSandboxState_SANDBOX_READY,
					[]*runtimeapi.Container{
						criLifecycleTestExpectedContainer("container-1", instanceName),
					},
				)
				client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
					return criLifecycleTestContainerStatus(
						"container-1",
						executor.model.ConfigHash(),
						runtimeapi.ContainerState_CONTAINER_EXITED,
						now.Add(-time.Minute),
					), nil
				}
				client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
					return &runtimeapi.Image{}, nil
				}
				client.removeContainer = func(context.Context, string) error {
					if fail() {
						return sentinel
					}
					return nil
				}
				client.createContainer = func(
					context.Context,
					string,
					*runtimeapi.ContainerConfig,
					*runtimeapi.PodSandboxConfig,
				) (string, error) {
					return "container-new", nil
				}
			},
			errorSubstr: "CRI workload cleanup stage failed while removing the existing workload container",
			assertFirst: func(t *testing.T, names []string, client *criLifecycleTestClient) {
				assert.Equal(t, []string{
					"ListPodSandboxes",
					"PodSandboxStatus",
					"ListContainers",
					"ContainerStatus",
					"ImageStatus",
					"RemoveContainer",
				}, names)
				assert.Zero(t, client.callCount("CreateContainer"))
				assert.Zero(t, client.callCount("StartContainer"))
			},
		},
		{
			name: "remove unready sandbox error",
			configure: func(client *criLifecycleTestClient, executor *criExecutor, fail func() bool) {
				criLifecycleTestWireSingle(
					client,
					runtimeapi.PodSandboxState_SANDBOX_NOTREADY,
					[]*runtimeapi.Container{
						criLifecycleTestExpectedContainer("container-1", instanceName),
					},
				)
				client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
					return &runtimeapi.Image{}, nil
				}
				client.removePodSandbox = func(context.Context, string) error {
					if fail() {
						return sentinel
					}
					return nil
				}
				client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
					return "sandbox-new", nil
				}
				client.createContainer = func(
					context.Context,
					string,
					*runtimeapi.ContainerConfig,
					*runtimeapi.PodSandboxConfig,
				) (string, error) {
					return "container-new", nil
				}
			},
			errorSubstr: "CRI sandbox cleanup stage failed while removing the owned sandbox",
			assertFirst: func(t *testing.T, names []string, client *criLifecycleTestClient) {
				assert.Equal(t, []string{
					"ListPodSandboxes",
					"PodSandboxStatus",
					"ListContainers",
					"ImageStatus",
					"RemovePodSandbox",
				}, names)
				assert.Zero(t, client.callCount("RunPodSandbox"))
				assert.Zero(t, client.callCount("CreateContainer"))
				assert.Zero(t, client.callCount("StartContainer"))
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			effective := criLifecycleTestEffective(t, tc.effective)
			client := &criLifecycleTestClient{}
			executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
			executor.clock = func() time.Time { return now }
			recorder := newCRILifecycleTestStreamRecorder()
			recorder.install(executor)
			failing := true
			fail := func() bool { return failing }
			tc.configure(client, executor, fail)

			err := executor.StartupEnsure(t.Context())
			require.Error(t, err)
			assert.ErrorIs(t, err, sentinel)
			assert.Contains(t, err.Error(), tc.errorSubstr)
			assert.Contains(t, err.Error(), "next valid command will rediscover")
			tc.assertFirst(t, client.methodNames(), client)
			assert.Empty(t, recorder.openCalls())

			failing = false
			require.NoError(t, executor.StartupEnsure(t.Context()))
			assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
			probeOpens := recorder.openCalls()
			require.Len(t, probeOpens, 1)
			startCalls := client.callsByName("StartContainer")
			require.NotEmpty(t, startCalls)
			assert.NotEmpty(t, startCalls[len(startCalls)-1].ContainerID)
			assert.Equal(t, startCalls[len(startCalls)-1].ContainerID, probeOpens[0].ContainerID)
			assert.Equal(t, "true", probeOpens[0].command())
		})
	}

	t.Run("empty sandbox and container IDs are rejected without start", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return nil, nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
			return "", nil
		}
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "empty sandbox ID")
		assert.Zero(t, client.callCount("CreateContainer"))
		assert.Zero(t, client.callCount("StartContainer"))

		client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
			return "sandbox-new", nil
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			return "", nil
		}
		err = executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "empty container ID")
		assert.Zero(t, client.callCount("StartContainer"))
		assert.Empty(t, recorder.openCalls())
	})
}

func criLifecycleTestWaitValue[T any](t *testing.T, ch <-chan T) T {
	t.Helper()
	select {
	case value := <-ch:
		return value
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for test value")
		var zero T
		return zero
	}
}

func criLifecycleTestWaitClosed(t *testing.T, ch <-chan struct{}, description string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for %s", description)
	}
}

func TestCRIGuardSingleFlightAndDiscoverConcurrency(t *testing.T) {
	const instanceName = "bot-123"
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)

	t.Run("concurrent ensure serializes recovery and second call rediscovers", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		executor.clock = func() time.Time { return now }
		hash := executor.model.ConfigHash()
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)

		var stateMu sync.Mutex
		created := false
		entered := make(chan struct{})
		release := make(chan struct{})
		client.listPodSandboxes = func(ctx context.Context, _ map[string]string) ([]*runtimeapi.PodSandbox, error) {
			stateMu.Lock()
			listCall := client.callCount("ListPodSandboxes")
			stateMu.Unlock()
			if listCall == 1 {
				close(entered)
				select {
				case <-release:
				case <-ctx.Done():
					return nil, ctx.Err()
				}
			}
			stateMu.Lock()
			c := created
			stateMu.Unlock()
			if !c {
				return nil, nil
			}
			return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceName)}, nil
		}
		client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
			return &runtimeapi.PodSandboxStatus{Id: "sandbox-1", State: runtimeapi.PodSandboxState_SANDBOX_READY}, nil
		}
		client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
			return []*runtimeapi.Container{criLifecycleTestExpectedContainer("container-1", instanceName)}, nil
		}
		client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
			return criLifecycleTestContainerStatus(
				"container-1",
				hash,
				runtimeapi.ContainerState_CONTAINER_RUNNING,
				now.Add(-time.Minute),
			), nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
			return "sandbox-1", nil
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			return "container-1", nil
		}
		client.startContainer = func(context.Context, string) error {
			stateMu.Lock()
			created = true
			stateMu.Unlock()
			return nil
		}

		guardWaitReached := make(chan struct{})
		var guardWaitOnce sync.Once
		executor.guardWaitHook = func() {
			guardWaitOnce.Do(func() {
				close(guardWaitReached)
			})
		}
		firstDone := make(chan error, 1)
		go func() {
			firstDone <- executor.StartupEnsure(t.Context())
		}()
		criLifecycleTestWaitClosed(t, entered, "first ensure to enter discovery")

		secondDone := make(chan error, 1)
		go func() {
			secondDone <- executor.StartupEnsure(t.Context())
		}()
		criLifecycleTestWaitClosed(t, guardWaitReached, "second ensure to reach the recovery guard wait")
		assert.Equal(t, 1, client.callCount("ListPodSandboxes"))
		select {
		case err := <-secondDone:
			t.Fatalf("second StartupEnsure completed while first held guard: %v", err)
		default:
		}

		close(release)
		require.NoError(t, criLifecycleTestWaitValue(t, firstDone))
		require.NoError(t, criLifecycleTestWaitValue(t, secondDone))
		assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
		assert.Equal(t, 1, client.callCount("ImageStatus"))
		assert.Equal(t, 1, client.callCount("RunPodSandbox"))
		assert.Equal(t, 1, client.callCount("CreateContainer"))
		assert.Equal(t, 1, client.callCount("StartContainer"))
		opens := recorder.openCalls()
		require.Len(t, opens, 1)
		assert.Equal(t, "container-1", opens[0].ContainerID)
		executor.verified.Lock()
		assert.Equal(t, "container-1", executor.verifiedContainerID)
		executor.verified.Unlock()
	})

	t.Run("waiting ensure respects context cancellation and releases cleanly", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		entered := make(chan struct{})
		release := make(chan struct{})
		blocked := true
		client.listPodSandboxes = func(ctx context.Context, _ map[string]string) ([]*runtimeapi.PodSandbox, error) {
			if blocked {
				blocked = false
				close(entered)
				select {
				case <-release:
				case <-ctx.Done():
					return nil, ctx.Err()
				}
			}
			return nil, nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
			return "sandbox-1", nil
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			return "container-1", nil
		}

		firstDone := make(chan error, 1)
		go func() {
			firstDone <- executor.StartupEnsure(t.Context())
		}()
		criLifecycleTestWaitClosed(t, entered, "first ensure to hold the recovery guard")

		waitCtx, cancel := context.WithTimeout(t.Context(), 75*time.Millisecond)
		defer cancel()
		err := executor.StartupEnsure(waitCtx)
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Contains(t, err.Error(), "single-flight recovery guard")
		assert.Contains(t, err.Error(), "made no CRI calls")
		assert.Contains(t, err.Error(), "rediscover")
		assert.Equal(t, 1, client.callCount("ListPodSandboxes"))
		assert.Empty(t, recorder.openCalls())

		close(release)
		require.NoError(t, criLifecycleTestWaitValue(t, firstDone))
		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
		executor.verified.Lock()
		assert.Equal(t, "container-1", executor.verifiedContainerID)
		executor.verified.Unlock()
	})

	t.Run("discover does not wait for guard or mutate state", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		executor.verifiedContainerID = "preset-verified"
		entered := make(chan struct{})
		release := make(chan struct{})
		var calls atomic.Int32
		client.listPodSandboxes = func(ctx context.Context, _ map[string]string) ([]*runtimeapi.PodSandbox, error) {
			if calls.Add(1) == 1 {
				close(entered)
				select {
				case <-release:
				case <-ctx.Done():
					return nil, ctx.Err()
				}
			}
			return nil, nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
			return "sandbox-1", nil
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			return "container-1", nil
		}

		firstDone := make(chan error, 1)
		go func() {
			firstDone <- executor.StartupEnsure(t.Context())
		}()
		criLifecycleTestWaitClosed(t, entered, "first ensure to enter discovery")

		discoverDone := make(chan criDiscovery, 1)
		go func() {
			discoverDone <- executor.Discover(t.Context())
		}()
		discovery := criLifecycleTestWaitValue(t, discoverDone)
		assert.Equal(t, criStatusMissing, discovery.Status)
		assert.True(t, discovery.RecreationPending)
		assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
		executor.verified.Lock()
		assert.Equal(t, "preset-verified", executor.verifiedContainerID)
		executor.verified.Unlock()
		assert.Zero(t, client.callCount("RunPodSandbox"))
		assert.Zero(t, client.callCount("CreateContainer"))
		assert.Zero(t, client.callCount("StartContainer"))

		close(release)
		require.NoError(t, criLifecycleTestWaitValue(t, firstDone))
	})

	t.Run("active user stream is outside guard and lifetime expiry does not cancel it", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.Lifetime = 10 * time.Second
		})
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		var clockMu sync.Mutex
		currentTime := now
		executor.clock = func() time.Time {
			clockMu.Lock()
			defer clockMu.Unlock()
			return currentTime
		}
		hash := executor.model.ConfigHash()
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)

		var stateMu sync.Mutex
		currentContainer := "container-1"
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceName)}, nil
		}
		client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
			return &runtimeapi.PodSandboxStatus{Id: "sandbox-1", State: runtimeapi.PodSandboxState_SANDBOX_READY}, nil
		}
		client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
			stateMu.Lock()
			id := currentContainer
			stateMu.Unlock()
			return []*runtimeapi.Container{criLifecycleTestExpectedContainer(id, instanceName)}, nil
		}
		client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
			return criLifecycleTestContainerStatus(
				id,
				hash,
				runtimeapi.ContainerState_CONTAINER_RUNNING,
				now,
			), nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			stateMu.Lock()
			currentContainer = "container-2"
			stateMu.Unlock()
			return "container-2", nil
		}

		require.NoError(t, executor.StartupEnsure(t.Context()))
		executor.verified.Lock()
		assert.Equal(t, "container-1", executor.verifiedContainerID)
		executor.verified.Unlock()

		streamStarted := make(chan context.Context, 1)
		containerRemoved := make(chan struct{})
		streamInterrupted := make(chan struct{}, 1)
		finishInterrupted := make(chan struct{})
		var removedOnce sync.Once
		client.removeContainer = func(_ context.Context, id string) error {
			if id == "container-1" {
				removedOnce.Do(func() {
					close(containerRemoved)
				})
			}
			return nil
		}
		recorder.setStreamHook(func(
			ctx context.Context,
			open criLifecycleTestOpenCall,
			stdout io.Writer,
			_ io.Writer,
		) StreamOutcome {
			if open.command() == "true" {
				return StreamOutcome{Established: true}
			}
			streamStarted <- ctx
			select {
			case <-containerRemoved:
				streamInterrupted <- struct{}{}
				select {
				case <-finishInterrupted:
					return StreamOutcome{
						Established: true,
						Err:         errors.New("CRI stream connection was reset after the workload container was removed"),
					}
				case <-ctx.Done():
					return StreamOutcome{Established: true, Err: ctx.Err()}
				}
			case <-ctx.Done():
				return StreamOutcome{Established: true, Err: ctx.Err()}
			}
		})

		type foregroundOutcome struct {
			result Result
			err    error
		}
		firstDone := make(chan foregroundOutcome, 1)
		go func() {
			result, err := executor.Execute(t.Context(), Request{
				Command: "sleep-stream",
				Shell:   effective.Shell,
				Timeout: effective.Timeout,
			})
			firstDone <- foregroundOutcome{result: result, err: err}
		}()
		execCtx := criLifecycleTestWaitValue(t, streamStarted)
		assert.NoError(t, execCtx.Err())

		clockMu.Lock()
		currentTime = now.Add(11 * time.Second)
		clockMu.Unlock()

		recoveryDone := make(chan error, 1)
		go func() {
			recoveryDone <- executor.StartupEnsure(t.Context())
		}()
		require.NoError(t, criLifecycleTestWaitValue(t, recoveryDone))
		criLifecycleTestWaitClosed(t, streamInterrupted, "fake container removal to interrupt the active stream")
		assert.NoError(t, execCtx.Err(), "recovery must not cancel an active user stream")
		assert.Equal(t, []string{"container-1"}, func() []string {
			out := make([]string, 0)
			for _, call := range client.callsByName("RemoveContainer") {
				out = append(out, call.ContainerID)
			}
			return out
		}())
		createCalls := client.callsByName("CreateContainer")
		require.Len(t, createCalls, 1)
		assert.Equal(t, "sandbox-1", createCalls[0].SandboxID)
		startCalls := client.callsByName("StartContainer")
		require.Len(t, startCalls, 1)
		assert.Equal(t, "container-2", startCalls[0].ContainerID)
		assert.Zero(t, client.callCount("RemovePodSandbox"))
		assert.Zero(t, client.callCount("RunPodSandbox"))
		probes := recorder.opensForCommand("true")
		require.Len(t, probes, 2)
		assert.Equal(t, "container-1", probes[0].ContainerID)
		assert.Equal(t, "container-2", probes[1].ContainerID)
		userOpens := recorder.opensForCommand("sleep-stream")
		require.Len(t, userOpens, 1)
		assert.Equal(t, "container-1", userOpens[0].ContainerID)

		close(finishInterrupted)
		oldOutcome := criLifecycleTestWaitValue(t, firstDone)
		require.Error(t, oldOutcome.err)
		assert.Contains(t, oldOutcome.err.Error(), "CRI stream stage failed after the command stream was established")
		assert.Contains(t, oldOutcome.err.Error(), "outcome is unknown")
		assert.Contains(t, oldOutcome.err.Error(), "not replayed")
		assert.Empty(t, oldOutcome.result.payload)
		assert.Len(t, recorder.opensForCommand("sleep-stream"), 1, "old command must not be replayed")
		executor.verified.Lock()
		assert.Equal(t, "container-2", executor.verifiedContainerID)
		executor.verified.Unlock()
	})

	t.Run("verified cache keys container id", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		executor.clock = func() time.Time { return now }
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		hash := executor.model.ConfigHash()
		var stateMu sync.Mutex
		containerID := "container-1"
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceName)}, nil
		}
		client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
			return &runtimeapi.PodSandboxStatus{Id: "sandbox-1", State: runtimeapi.PodSandboxState_SANDBOX_READY}, nil
		}
		client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
			stateMu.Lock()
			id := containerID
			stateMu.Unlock()
			return []*runtimeapi.Container{criLifecycleTestExpectedContainer(id, instanceName)}, nil
		}
		client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
			return criLifecycleTestContainerStatus(
				id,
				hash,
				runtimeapi.ContainerState_CONTAINER_RUNNING,
				now.Add(-time.Minute),
			), nil
		}

		require.NoError(t, executor.StartupEnsure(t.Context()))
		require.Len(t, recorder.opensForCommand("true"), 1)
		assert.Equal(t, "container-1", recorder.opensForCommand("true")[0].ContainerID)

		stateMu.Lock()
		containerID = "container-2"
		stateMu.Unlock()
		require.NoError(t, executor.StartupEnsure(t.Context()))
		probes := recorder.opensForCommand("true")
		require.Len(t, probes, 2)
		assert.Equal(t, "container-2", probes[1].ContainerID)
		executor.verified.Lock()
		assert.Equal(t, "container-2", executor.verifiedContainerID)
		executor.verified.Unlock()

		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Len(t, recorder.opensForCommand("true"), 2)
	})
}

func TestCRIProbeBehaviorAndDiagnostics(t *testing.T) {
	const instanceName = "bot-123"
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)

	setupRunningUnverified := func(
		t *testing.T,
	) (*criExecutor, *criLifecycleTestClient, *criLifecycleTestStreamRecorder, config.ShellEffective) {
		t.Helper()
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		executor.clock = func() time.Time { return now }
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		criLifecycleTestWireRunning(client, executor, instanceName, now.Add(-time.Minute))
		return executor, client, recorder, effective
	}

	assertNoWorkloadMutation := func(t *testing.T, client *criLifecycleTestClient) {
		t.Helper()
		assert.Zero(t, client.callCount("RemovePodSandbox"))
		assert.Zero(t, client.callCount("RemoveContainer"))
		assert.Zero(t, client.callCount("RunPodSandbox"))
		assert.Zero(t, client.callCount("CreateContainer"))
		assert.Zero(t, client.callCount("StartContainer"))
		assert.Zero(t, client.callCount("ImageStatus"))
		assert.Zero(t, client.callCount("PullImage"))
	}

	t.Run("successful probe uses fixed launcher and 60s bounded attempt", func(t *testing.T) {
		executor, client, recorder, effective := setupRunningUnverified(t)
		logs := criLifecycleTestCaptureLogs(t)
		require.NoError(t, executor.StartupEnsure(t.Context()))
		assertNoWorkloadMutation(t, client)
		opens := recorder.openCalls()
		require.Len(t, opens, 1)
		open := opens[0]
		assert.Equal(t, "container-1", open.ContainerID)
		require.Len(t, open.Argv, 8)
		assert.Equal(t, effective.Shell, open.Argv[0])
		assert.Equal(t, "-c", open.Argv[1])
		assert.Equal(t, foregroundLauncherScript, open.Argv[2])
		assert.Equal(t, launcherProcessName, open.Argv[3])
		assert.Equal(t, "", open.Argv[4])
		assert.Equal(t, effective.Shell, open.Argv[5])
		assert.Equal(t, "true", open.Argv[6])
		assert.Len(t, open.Argv[7], 32)
		assert.Regexp(t, "^[0-9a-f]{32}$", open.Argv[7])
		deadline, ok := open.Ctx.Deadline()
		require.True(t, ok)
		remaining := time.Until(deadline)
		assert.Positive(t, remaining)
		assert.LessOrEqual(t, remaining, criProbeAttemptTimeout)
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "probe", "success"))
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "startup", "success"))
		executor.verified.Lock()
		assert.Equal(t, "container-1", executor.verifiedContainerID)
		executor.verified.Unlock()
	})

	t.Run("probe nonzero while container remains running reports observation without removal", func(t *testing.T) {
		for _, tc := range []struct {
			name     string
			exitCode int
			wantText []string
		}{
			{
				name:     "shell not found",
				exitCode: 127,
				wantText: []string{"status 127", "container is still running", "configured shell", "shell.cri.command", "shell.cri.args"},
			},
			{
				name:     "other nonzero",
				exitCode: 3,
				wantText: []string{"status 3", "container is still running", "observation", "shell.cri.command", "shell.cri.args"},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				executor, client, recorder, _ := setupRunningUnverified(t)
				recorder.setStreamHook(func(
					context.Context,
					criLifecycleTestOpenCall,
					io.Writer,
					io.Writer,
				) StreamOutcome {
					return StreamOutcome{
						Established: true,
						Err:         criLifecycleTestExitError{code: tc.exitCode},
					}
				})
				logs := criLifecycleTestCaptureLogs(t)
				err := executor.StartupEnsure(t.Context())
				require.Error(t, err)
				for _, fragment := range tc.wantText {
					assert.Contains(t, err.Error(), fragment)
				}
				assert.Contains(t, err.Error(), "not stopped or removed")
				assertNoWorkloadMutation(t, client)
				assert.GreaterOrEqual(t, client.callCount("ContainerStatus"), 2)
				assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "probe", "failed"))
				assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "startup", "failed"))
				executor.verified.Lock()
				assert.Empty(t, executor.verifiedContainerID)
				executor.verified.Unlock()
			})
		}
	})

	t.Run("probe exited container reports startup diagnostic without removal", func(t *testing.T) {
		for _, exitCode := range []int{1, 127} {
			t.Run(fmt.Sprintf("exit %d", exitCode), func(t *testing.T) {
				executor, client, recorder, _ := setupRunningUnverified(t)
				var statusCalls atomic.Int32
				client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
					if statusCalls.Add(1) == 1 {
						return criLifecycleTestContainerStatus(
							id,
							executor.model.ConfigHash(),
							runtimeapi.ContainerState_CONTAINER_RUNNING,
							now.Add(-time.Minute),
						), nil
					}
					return criLifecycleTestContainerStatus(
						id,
						executor.model.ConfigHash(),
						runtimeapi.ContainerState_CONTAINER_EXITED,
						now.Add(-time.Minute),
					), nil
				}
				recorder.setStreamHook(func(
					context.Context,
					criLifecycleTestOpenCall,
					io.Writer,
					io.Writer,
				) StreamOutcome {
					return StreamOutcome{
						Established: true,
						Err:         criLifecycleTestExitError{code: exitCode},
					}
				})
				err := executor.StartupEnsure(t.Context())
				require.Error(t, err)
				assert.Contains(t, err.Error(), "no longer running")
				assert.Contains(t, err.Error(), "startup process")
				assert.Contains(t, err.Error(), "shell.cri.command")
				assert.Contains(t, err.Error(), "shell.cri.args")
				if exitCode == 127 {
					assert.Contains(t, err.Error(), "status 127")
					assert.Contains(t, err.Error(), "configured shell")
				}
				assert.Contains(t, err.Error(), "not stopped or removed")
				assertNoWorkloadMutation(t, client)
			})
		}
	})

	t.Run("probe open error for absent container points to startup configuration", func(t *testing.T) {
		executor, client, recorder, _ := setupRunningUnverified(t)
		recorder.setOpenHook(func(context.Context, string, []string) error {
			return errors.New("CRI exec negotiation failed: the runtime resource was not found (container absent)")
		})
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no longer running")
		assert.Contains(t, err.Error(), "startup process")
		assert.Contains(t, err.Error(), "shell.cri.command")
		assert.Contains(t, err.Error(), "shell.cri.args")
		assert.Contains(t, err.Error(), "not stopped or removed")
		assertNoWorkloadMutation(t, client)
	})

	t.Run("probe open error with not running phrasing reports exited startup", func(t *testing.T) {
		for _, message := range []string{
			"CRI exec negotiation failed: container not running (foo)",
			"CRI exec negotiation failed: container is not running",
			"CRI exec negotiation failed: Container Is Not Running",
		} {
			t.Run(message, func(t *testing.T) {
				executor, client, recorder, _ := setupRunningUnverified(t)
				recorder.setOpenHook(func(context.Context, string, []string) error {
					return errors.New(message)
				})
				err := executor.StartupEnsure(t.Context())
				require.Error(t, err)
				assert.Contains(t, err.Error(), "no longer running")
				assert.Contains(t, err.Error(), "startup process")
				assert.Contains(t, err.Error(), "shell.cri.command")
				assert.Contains(t, err.Error(), "shell.cri.args")
				assert.Contains(t, err.Error(), "not stopped or removed")
				assert.NotContains(t, err.Error(), "remains running")
				assert.NotContains(t, err.Error(), "streaming listener")
				assert.NotContains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
				assertNoWorkloadMutation(t, client)
			})
		}
	})

	t.Run("probe open error for missing executable does not claim exited container", func(t *testing.T) {
		executor, client, recorder, _ := setupRunningUnverified(t)
		recorder.setOpenHook(func(context.Context, string, []string) error {
			return errors.New("CRI exec negotiation failed: exec: \"sh\": executable file not found in $PATH")
		})
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "executable file not found")
		assert.Contains(t, err.Error(), "in the image")
		assert.Contains(t, err.Error(), "configured shell")
		assert.Contains(t, err.Error(), "shell.cri.image")
		assert.Contains(t, err.Error(), "remains running")
		assert.Contains(t, err.Error(), "not stopped or removed")
		assert.NotContains(t, err.Error(), "no longer running")
		assert.NotContains(t, err.Error(), "startup process")
		assert.NotContains(t, err.Error(), "could not be verified")
		assert.NotContains(t, err.Error(), "exec:")
		assert.NotContains(t, err.Error(), "$PATH")
		assert.GreaterOrEqual(t, client.callCount("ContainerStatus"), 2)
		assertNoWorkloadMutation(t, client)
	})

	t.Run("probe open error for missing executable with unverifiable state keeps shell guidance", func(t *testing.T) {
		executor, client, recorder, _ := setupRunningUnverified(t)
		var statusCalls atomic.Int32
		client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
			if statusCalls.Add(1) == 1 {
				return criLifecycleTestContainerStatus(
					id,
					executor.model.ConfigHash(),
					runtimeapi.ContainerState_CONTAINER_RUNNING,
					now.Add(-time.Minute),
				), nil
			}
			return nil, errors.New("container status lookup failed")
		}
		recorder.setOpenHook(func(context.Context, string, []string) error {
			return errors.New(`OCI runtime exec failed: exec: "sh": executable file not found in $PATH`)
		})
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "could not be verified")
		assert.Contains(t, err.Error(), "configured shell")
		assert.Contains(t, err.Error(), "in the image")
		assert.Contains(t, err.Error(), "shell.cri.image")
		assert.Contains(t, err.Error(), "not stopped or removed")
		assert.NotContains(t, err.Error(), "remains running")
		assert.NotContains(t, err.Error(), "OCI runtime")
		assert.NotContains(t, err.Error(), "not found in $PATH")
		assert.GreaterOrEqual(t, statusCalls.Load(), int32(2))
		assertNoWorkloadMutation(t, client)
	})

	t.Run("probe post-upgrade missing executable reports configured shell image diagnostics", func(t *testing.T) {
		executor, client, recorder, _ := setupRunningUnverified(t)
		recorder.setStreamHook(func(
			context.Context,
			criLifecycleTestOpenCall,
			io.Writer,
			io.Writer,
		) StreamOutcome {
			return StreamOutcome{
				Established: true,
				Err:         errors.New(`OCI runtime exec failed: exec: "sh": executable file not found in $PATH`),
			}
		})
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "after the readiness command stream was established")
		assert.Contains(t, err.Error(), "the configured shell executable could not be launched")
		assert.Contains(t, err.Error(), "executable file not found in the image")
		assert.Contains(t, err.Error(), "configured shell")
		assert.Contains(t, err.Error(), "shell.cri.image")
		assert.Contains(t, err.Error(), "remains running")
		assert.Contains(t, err.Error(), "not stopped or removed")
		assert.Contains(t, err.Error(), "the command may have run or may still be running in the shared container and the outcome is unknown")
		assert.NotContains(t, err.Error(), "OCI runtime")
		assert.NotContains(t, err.Error(), "not found in $PATH")
		assert.GreaterOrEqual(t, client.callCount("ContainerStatus"), 2)
		assertNoWorkloadMutation(t, client)
	})

	t.Run("probe open error with unverifiable container state does not claim running", func(t *testing.T) {
		executor, client, recorder, _ := setupRunningUnverified(t)
		var statusCalls atomic.Int32
		client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
			if statusCalls.Add(1) == 1 {
				return criLifecycleTestContainerStatus(
					id,
					executor.model.ConfigHash(),
					runtimeapi.ContainerState_CONTAINER_RUNNING,
					now.Add(-time.Minute),
				), nil
			}
			return nil, errors.New("container status lookup failed")
		}
		recorder.setOpenHook(func(context.Context, string, []string) error {
			return errors.New("CRI exec negotiation failed ambiguously at http://127.0.0.1:43210/exec/session?token=sentinel")
		})
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "could not be verified")
		assert.Contains(t, err.Error(), "not stopped or removed")
		assert.NotContains(t, err.Error(), "remains running")
		assert.NotContains(t, err.Error(), "no longer running")
		assert.NotContains(t, err.Error(), "startup process")
		assert.NotContains(t, err.Error(), "sentinel")
		assert.NotContains(t, err.Error(), "http://")
		assert.GreaterOrEqual(t, statusCalls.Load(), int32(2))
		assertNoWorkloadMutation(t, client)
	})

	t.Run("probe open error with exited container reports startup diagnostic", func(t *testing.T) {
		executor, client, recorder, _ := setupRunningUnverified(t)
		var statusCalls atomic.Int32
		client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
			state := runtimeapi.ContainerState_CONTAINER_EXITED
			if statusCalls.Add(1) == 1 {
				state = runtimeapi.ContainerState_CONTAINER_RUNNING
			}
			return criLifecycleTestContainerStatus(
				id,
				executor.model.ConfigHash(),
				state,
				now.Add(-time.Minute),
			), nil
		}
		recorder.setOpenHook(func(context.Context, string, []string) error {
			return errors.New("CRI exec negotiation failed ambiguously")
		})
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no longer running")
		assert.Contains(t, err.Error(), "startup process")
		assert.Contains(t, err.Error(), "not stopped or removed")
		assert.GreaterOrEqual(t, statusCalls.Load(), int32(2))
		assertNoWorkloadMutation(t, client)
	})

	t.Run("probe unsupported streaming protocol with launch evidence reports unknown outcome", func(t *testing.T) {
		executor, client, recorder, _ := setupRunningUnverified(t)
		recorder.setStreamHook(func(
			context.Context,
			criLifecycleTestOpenCall,
			io.Writer,
			io.Writer,
		) StreamOutcome {
			return StreamOutcome{
				Observed101: true,
				Err:         newCRIUnsupportedStreamProtocolError(),
			}
		})
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.ErrorIs(t, err, errCRIUnsupportedStreamProtocol)
		assert.Contains(t, err.Error(), "after the readiness command stream was established")
		assert.Contains(t, err.Error(), "the probe stream did not report a normal exit status")
		assert.Contains(t, err.Error(), "the streaming listener returned a 101 upgrade with an unsupported stream protocol version")
		assert.Contains(t, err.Error(), "remains running")
		assert.Contains(t, err.Error(), "not stopped or removed")
		assert.Contains(t, err.Error(), "the command may have run or may still be running in the shared container and the outcome is unknown")
		assert.Contains(t, err.Error(), "inspect the shared workload before deciding whether to retry because retrying may run the command again")
		assert.NotContains(t, err.Error(), "not confirmed started")
		assert.NotContains(t, err.Error(), "before the readiness command stream was established")
		assert.NotContains(t, err.Error(), "no longer running")
		assert.NotContains(t, err.Error(), "startup process")
		assert.GreaterOrEqual(t, client.callCount("ContainerStatus"), 2)
		assertNoWorkloadMutation(t, client)
	})

	t.Run("probe unsupported streaming protocol without launch evidence keeps protocol error", func(t *testing.T) {
		executor, client, recorder, _ := setupRunningUnverified(t)
		recorder.setStreamHook(func(
			context.Context,
			criLifecycleTestOpenCall,
			io.Writer,
			io.Writer,
		) StreamOutcome {
			return StreamOutcome{Err: newCRIUnsupportedStreamProtocolError()}
		})
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.ErrorIs(t, err, errCRIUnsupportedStreamProtocol)
		assert.Contains(t, err.Error(), "the streaming listener returned a 101 upgrade with an unsupported stream protocol version")
		assert.Contains(t, err.Error(), "V5-V1")
		assert.Contains(t, err.Error(), "not confirmed started")
		assert.NotContains(t, err.Error(), "outcome is unknown")
		assert.NotContains(t, err.Error(), "after the readiness command stream was established")
		assertNoWorkloadMutation(t, client)
	})

	t.Run("probe generic stream error with exited container reports startup diagnostic", func(t *testing.T) {
		for _, established := range []bool{false, true} {
			t.Run(fmt.Sprintf("established=%t", established), func(t *testing.T) {
				executor, client, recorder, _ := setupRunningUnverified(t)
				var statusCalls atomic.Int32
				client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
					state := runtimeapi.ContainerState_CONTAINER_EXITED
					if statusCalls.Add(1) == 1 {
						state = runtimeapi.ContainerState_CONTAINER_RUNNING
					}
					return criLifecycleTestContainerStatus(
						id,
						executor.model.ConfigHash(),
						state,
						now.Add(-time.Minute),
					), nil
				}
				recorder.setStreamHook(func(
					context.Context,
					criLifecycleTestOpenCall,
					io.Writer,
					io.Writer,
				) StreamOutcome {
					return StreamOutcome{Established: established, Err: errors.New("stream failed")}
				})
				err := executor.StartupEnsure(t.Context())
				require.Error(t, err)
				assert.Contains(t, err.Error(), "no longer running")
				assert.Contains(t, err.Error(), "startup process")
				assert.Contains(t, err.Error(), "shell.cri.command")
				assert.Contains(t, err.Error(), "shell.cri.args")
				assert.Contains(t, err.Error(), "not stopped or removed")
				assert.NotContains(t, err.Error(), "remains running")
				assert.NotContains(t, err.Error(), "streaming listener")
				assert.NotContains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
				assert.GreaterOrEqual(t, statusCalls.Load(), int32(2))
				assertNoWorkloadMutation(t, client)
			})
		}
	})

	t.Run("probe late 101 stream error reports post-establishment wording", func(t *testing.T) {
		executor, client, recorder, _ := setupRunningUnverified(t)
		recorder.setStreamHook(func(
			context.Context,
			criLifecycleTestOpenCall,
			io.Writer,
			io.Writer,
		) StreamOutcome {
			return StreamOutcome{
				Established: false,
				Observed101: true,
				Err:         errors.New("stream failed after late upgrade"),
			}
		})
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "after the readiness command stream was established")
		assert.Contains(t, err.Error(), "did not report a normal exit status")
		assert.NotContains(t, err.Error(), "before the readiness command stream was established")
		assert.NotContains(t, err.Error(), "no switched-protocol upgrade was observed")
		assert.Contains(t, err.Error(), "not stopped or removed")
		assert.Contains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
		assertNoWorkloadMutation(t, client)
	})

	t.Run("probe late 101 timeout reports post-establishment wording", func(t *testing.T) {
		executor, client, recorder, _ := setupRunningUnverified(t)
		recorder.setStreamHook(func(
			ctx context.Context,
			_ criLifecycleTestOpenCall,
			_ io.Writer,
			_ io.Writer,
		) StreamOutcome {
			<-ctx.Done()
			return StreamOutcome{
				Established: false,
				Observed101: true,
				Err:         ctx.Err(),
			}
		})
		startupCtx, cancel := context.WithTimeout(t.Context(), 75*time.Millisecond)
		defer cancel()
		err := executor.StartupEnsure(startupCtx)
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Contains(t, err.Error(), "after the command stream was established")
		assert.NotContains(t, err.Error(), "before the command stream was established")
		assert.NotContains(t, err.Error(), "no switched-protocol upgrade was observed")
		assert.Contains(t, err.Error(), "workload container was not stopped or removed")
		assert.Contains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
		assertNoWorkloadMutation(t, client)
	})

	t.Run("probe generic stream error with running container keeps listener guidance", func(t *testing.T) {
		for _, established := range []bool{false, true} {
			t.Run(fmt.Sprintf("established=%t", established), func(t *testing.T) {
				executor, client, recorder, _ := setupRunningUnverified(t)
				recorder.setStreamHook(func(
					context.Context,
					criLifecycleTestOpenCall,
					io.Writer,
					io.Writer,
				) StreamOutcome {
					return StreamOutcome{Established: established, Err: errors.New("stream failed")}
				})
				err := executor.StartupEnsure(t.Context())
				require.Error(t, err)
				assert.Contains(t, err.Error(), "remains running")
				assert.Contains(t, err.Error(), "not stopped or removed")
				assert.Contains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
				if established {
					assert.Contains(t, err.Error(), "after the readiness command stream was established")
				} else {
					assert.Contains(t, err.Error(), "before the readiness command stream was established")
				}
				assertNoWorkloadMutation(t, client)
			})
		}
	})

	t.Run("probe generic stream error with unverifiable container state avoids running claim", func(t *testing.T) {
		lookupCases := []struct {
			name  string
			after func() (*runtimeapi.ContainerStatus, error)
		}{
			{
				name: "lookup error",
				after: func() (*runtimeapi.ContainerStatus, error) {
					return nil, errors.New("container status lookup failed")
				},
			},
			{
				name: "nil status",
				after: func() (*runtimeapi.ContainerStatus, error) {
					return nil, nil //nolint:nilnil // Simulate an RPC response carrying no status object.
				},
			},
		}
		for _, established := range []bool{false, true} {
			for _, lookup := range lookupCases {
				t.Run(fmt.Sprintf("established=%t %s", established, lookup.name), func(t *testing.T) {
					executor, client, recorder, _ := setupRunningUnverified(t)
					var statusCalls atomic.Int32
					client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
						if statusCalls.Add(1) == 1 {
							return criLifecycleTestContainerStatus(
								id,
								executor.model.ConfigHash(),
								runtimeapi.ContainerState_CONTAINER_RUNNING,
								now.Add(-time.Minute),
							), nil
						}
						return lookup.after()
					}
					recorder.setStreamHook(func(
						context.Context,
						criLifecycleTestOpenCall,
						io.Writer,
						io.Writer,
					) StreamOutcome {
						return StreamOutcome{Established: established, Err: errors.New("stream failed")}
					})
					err := executor.StartupEnsure(t.Context())
					require.Error(t, err)
					assert.Contains(t, err.Error(), "could not be verified")
					assert.Contains(t, err.Error(), "not stopped or removed")
					assert.Contains(t, err.Error(), "shell.cri.runtimeEndpoint")
					assert.Contains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
					assert.NotContains(t, err.Error(), "remains running")
					assert.GreaterOrEqual(t, statusCalls.Load(), int32(2))
					assertNoWorkloadMutation(t, client)
				})
			}
		}
	})

	t.Run("probe container status identity mismatch or empty is unverified", func(t *testing.T) {
		for _, statusID := range []string{"container-other", ""} {
			t.Run(fmt.Sprintf("status id %q", statusID), func(t *testing.T) {
				executor, client, recorder, _ := setupRunningUnverified(t)
				var statusCalls atomic.Int32
				client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
					if statusCalls.Add(1) == 1 {
						return criLifecycleTestContainerStatus(
							id,
							executor.model.ConfigHash(),
							runtimeapi.ContainerState_CONTAINER_RUNNING,
							now.Add(-time.Minute),
						), nil
					}
					return criLifecycleTestContainerStatus(
						statusID,
						executor.model.ConfigHash(),
						runtimeapi.ContainerState_CONTAINER_RUNNING,
						now.Add(-time.Minute),
					), nil
				}
				recorder.setStreamHook(func(
					context.Context,
					criLifecycleTestOpenCall,
					io.Writer,
					io.Writer,
				) StreamOutcome {
					return StreamOutcome{Established: true, Err: errors.New("stream failed")}
				})
				err := executor.StartupEnsure(t.Context())
				require.Error(t, err)
				assert.Contains(t, err.Error(), "could not be verified")
				assert.Contains(t, err.Error(), "not stopped or removed")
				assert.NotContains(t, err.Error(), "remains running")
				assert.GreaterOrEqual(t, statusCalls.Load(), int32(2))
				assertNoWorkloadMutation(t, client)
			})
		}
	})

	t.Run("probe connect failure points to runtime endpoint and adapter", func(t *testing.T) {
		executor, client, recorder, _ := setupRunningUnverified(t)
		recorder.setOpenHook(func(context.Context, string, []string) error {
			return errors.New("CRI exec session negotiation failed: the runtime is unavailable; ensure the CRI adapter is running")
		})
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "CRI runtime is unavailable")
		assert.Contains(t, err.Error(), "shell.cri.runtimeEndpoint")
		assert.Contains(t, err.Error(), "adapter is running")
		assert.Contains(t, err.Error(), "not stopped or removed")
		assert.NotContains(t, err.Error(), "remains running")
		assertNoWorkloadMutation(t, client)
	})

	t.Run("probe establishment failures point to loopback listener and redact URL", func(t *testing.T) {
		urlSentinel := "http://127.0.0.1:43210/exec/session?token=session-url-sentinel"
		for _, tc := range []struct {
			name             string
			hook             func(*criLifecycleTestStreamRecorder)
			wantRunningClaim bool
		}{
			{
				name: "open error",
				hook: func(recorder *criLifecycleTestStreamRecorder) {
					recorder.setOpenHook(func(context.Context, string, []string) error {
						return fmt.Errorf("streaming listener failed for %s", urlSentinel)
					})
				},
			},
			{
				name:             "stream error before establishment",
				wantRunningClaim: true,
				hook: func(recorder *criLifecycleTestStreamRecorder) {
					recorder.setStreamHook(func(
						context.Context,
						criLifecycleTestOpenCall,
						io.Writer,
						io.Writer,
					) StreamOutcome {
						return StreamOutcome{
							Established: false,
							Err:         fmt.Errorf("streaming connection failed for %s", urlSentinel),
						}
					})
				},
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				executor, client, recorder, _ := setupRunningUnverified(t)
				tc.hook(recorder)
				err := executor.StartupEnsure(t.Context())
				require.Error(t, err)
				assert.Contains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
				assert.Contains(t, err.Error(), "loopback")
				assert.Contains(t, err.Error(), "not stopped or removed")
				if tc.wantRunningClaim {
					assert.Contains(t, err.Error(), "remains running")
				} else {
					assert.NotContains(t, err.Error(), "remains running")
				}
				assert.NotContains(t, err.Error(), "session-url-sentinel")
				assert.NotContains(t, err.Error(), urlSentinel)
				assertNoWorkloadMutation(t, client)
			})
		}
	})

	t.Run("probe stream error after establishment reports nonnormal exit without removal", func(t *testing.T) {
		executor, client, recorder, _ := setupRunningUnverified(t)
		recorder.setStreamHook(func(
			context.Context,
			criLifecycleTestOpenCall,
			io.Writer,
			io.Writer,
		) StreamOutcome {
			return StreamOutcome{
				Established: true,
				Err:         errors.New("stream ended with raw-output-sentinel and http://127.0.0.1:9999/exec?token=url-sentinel"),
			}
		})
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "did not report a normal exit status")
		assert.Contains(t, err.Error(), "remains running")
		assert.Contains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
		assert.NotContains(t, err.Error(), "raw-output-sentinel")
		assert.NotContains(t, err.Error(), "url-sentinel")
		assertNoWorkloadMutation(t, client)
	})

	t.Run("probe timeout reports 60s diagnostic and keeps workload", func(t *testing.T) {
		for _, established := range []bool{false, true} {
			t.Run(fmt.Sprintf("established=%t", established), func(t *testing.T) {
				executor, client, recorder, _ := setupRunningUnverified(t)
				recorder.setStreamHook(func(
					ctx context.Context,
					_ criLifecycleTestOpenCall,
					_ io.Writer,
					_ io.Writer,
				) StreamOutcome {
					<-ctx.Done()
					return StreamOutcome{Established: established, Err: ctx.Err()}
				})
				startupCtx, cancel := context.WithTimeout(t.Context(), 75*time.Millisecond)
				defer cancel()
				err := executor.StartupEnsure(startupCtx)
				require.Error(t, err)
				assert.ErrorIs(t, err, context.DeadlineExceeded)
				assert.Contains(t, err.Error(), "did not finish within 60 seconds")
				assert.Contains(t, err.Error(), "workload container was not stopped or removed")
				assert.NotContains(t, err.Error(), "remains running")
				assert.Contains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
				if !established {
					assert.Contains(t, err.Error(), "before the command stream was established")
				} else {
					assert.Contains(t, err.Error(), "after the command stream was established")
				}
				assertNoWorkloadMutation(t, client)
				executor.verified.Lock()
				assert.Empty(t, executor.verifiedContainerID)
				executor.verified.Unlock()

				recorder.setStreamHook(nil)
				require.NoError(t, executor.StartupEnsure(t.Context()))
				assert.GreaterOrEqual(t, len(recorder.openCalls()), 2)
				assertNoWorkloadMutation(t, client)
			})
		}
	})

	t.Run("probe marker generation failure executes nothing", func(t *testing.T) {
		executor, client, recorder, _ := setupRunningUnverified(t)
		executor.random = criLifecycleTestFailingReader{err: errors.New("entropy unavailable")}
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "random marker could not be generated")
		assert.Contains(t, err.Error(), "workload container was not stopped or removed")
		assert.NotContains(t, err.Error(), "remains running")
		assert.Empty(t, recorder.openCalls())
		assertNoWorkloadMutation(t, client)
	})
}

type criLifecycleTestFailingReader struct {
	err error
}

func (r criLifecycleTestFailingReader) Read([]byte) (int, error) {
	return 0, r.err
}

func TestCRILifecycleStartupBoundedAndNextCallRecovers(t *testing.T) {
	const instanceName = "bot-123"
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
	logs := criLifecycleTestCaptureLogs(t)

	effective := criLifecycleTestEffective(t, nil)
	client := &criLifecycleTestClient{}
	executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
	executor.clock = func() time.Time { return now }
	recorder := newCRILifecycleTestStreamRecorder()
	recorder.install(executor)
	recorder.setStreamHook(func(
		_ context.Context,
		open criLifecycleTestOpenCall,
		stdout io.Writer,
		_ io.Writer,
	) StreamOutcome {
		if open.command() == "true" {
			return StreamOutcome{Established: true}
		}
		_, _ = io.WriteString(stdout, "ok")
		return StreamOutcome{Established: true}
	})

	var deadlineMu sync.Mutex
	var observedDeadlines []time.Time
	startupErr := errors.New("runtime unavailable during startup")
	failing := true
	client.listPodSandboxes = func(ctx context.Context, _ map[string]string) ([]*runtimeapi.PodSandbox, error) {
		deadline, ok := ctx.Deadline()
		if ok {
			deadlineMu.Lock()
			observedDeadlines = append(observedDeadlines, deadline)
			deadlineMu.Unlock()
		}
		if failing {
			if !ok {
				t.Error("startup discovery context has no deadline")
			}
			return nil, startupErr
		}
		return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceName)}, nil
	}
	client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
		return &runtimeapi.PodSandboxStatus{Id: "sandbox-1", State: runtimeapi.PodSandboxState_SANDBOX_READY}, nil
	}
	client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
		return []*runtimeapi.Container{criLifecycleTestExpectedContainer("container-1", instanceName)}, nil
	}
	client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
		return criLifecycleTestContainerStatus(
			"container-1",
			executor.model.ConfigHash(),
			runtimeapi.ContainerState_CONTAINER_RUNNING,
			now.Add(-time.Minute),
		), nil
	}

	startupStarted := time.Now()
	err := executor.StartupEnsure(t.Context())
	require.Error(t, err)
	assert.ErrorIs(t, err, startupErr)
	assert.Contains(t, err.Error(), "CRI connect/discovery stage failed while listing owned shell sandboxes")
	assert.Contains(t, err.Error(), "shell.cri.runtimeEndpoint")
	assert.Contains(t, err.Error(), "no mutation was attempted")
	assert.Equal(t, []string{"ListPodSandboxes"}, client.methodNames())
	assert.Empty(t, recorder.openCalls())
	assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "recovery", "failed"))
	assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "startup", "failed"))
	assert.False(t, criLifecycleTestLogHasStageOutcome(logs, "probe", "success"))
	assert.False(t, criLifecycleTestLogHasStageOutcome(logs, "startup", "success"))

	deadlineMu.Lock()
	require.Len(t, observedDeadlines, 1)
	firstDeadline := observedDeadlines[0]
	deadlineMu.Unlock()
	assert.False(t, firstDeadline.Before(startupStarted.Add(criStartupAttemptTimeout-5*time.Second)))
	assert.False(t, firstDeadline.After(startupStarted.Add(criStartupAttemptTimeout+2*time.Second)))

	failing = false
	result, err := executor.Execute(t.Context(), Request{
		Command: "user-command",
		Shell:   effective.Shell,
		Timeout: effective.Timeout,
	})
	require.NoError(t, err)
	payload, err := result.JSON()
	require.NoError(t, err)
	assert.Contains(t, payload, `"status":"completed"`)
	assert.Contains(t, payload, `"exit_code":0`)
	assert.Contains(t, payload, `"stdout":"ok"`)
	assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
	opens := recorder.openCalls()
	require.Len(t, opens, 2)
	assert.Equal(t, "true", opens[0].command())
	assert.Equal(t, "user-command", opens[1].command())
	assert.Equal(t, "container-1", opens[1].ContainerID)
	assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "probe", "success"))
	assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "recovery", "success"))
	assert.Zero(t, client.callCount("RemovePodSandbox"))
	assert.Zero(t, client.callCount("RemoveContainer"))
	assert.Zero(t, client.callCount("RunPodSandbox"))
	assert.Zero(t, client.callCount("CreateContainer"))
	assert.Zero(t, client.callCount("StartContainer"))
	deadlineMu.Lock()
	assert.Len(t, observedDeadlines, 1)
	deadlineMu.Unlock()
}

func TestCRILifecycleStartupRespectsShorterCallerDeadlineAndReleasesGuard(t *testing.T) {
	const instanceName = "bot-123"
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
	effective := criLifecycleTestEffective(t, nil)
	client := &criLifecycleTestClient{}
	executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
	executor.clock = func() time.Time { return now }
	recorder := newCRILifecycleTestStreamRecorder()
	recorder.install(executor)

	var observedDeadline time.Time
	block := true
	client.listPodSandboxes = func(ctx context.Context, _ map[string]string) ([]*runtimeapi.PodSandbox, error) {
		deadline, ok := ctx.Deadline()
		if ok {
			observedDeadline = deadline
		}
		if block {
			<-ctx.Done()
			return nil, ctx.Err()
		}
		return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceName)}, nil
	}
	client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
		return &runtimeapi.PodSandboxStatus{Id: "sandbox-1", State: runtimeapi.PodSandboxState_SANDBOX_READY}, nil
	}
	client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
		return []*runtimeapi.Container{criLifecycleTestExpectedContainer("container-1", instanceName)}, nil
	}
	client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
		return criLifecycleTestContainerStatus(
			"container-1",
			executor.model.ConfigHash(),
			runtimeapi.ContainerState_CONTAINER_RUNNING,
			now.Add(-time.Minute),
		), nil
	}

	shortCtx, cancel := context.WithTimeout(t.Context(), 75*time.Millisecond)
	defer cancel()
	started := time.Now()
	err := executor.StartupEnsure(shortCtx)
	require.Error(t, err)
	assert.ErrorIs(t, err, context.DeadlineExceeded)
	assert.Contains(t, err.Error(), "CRI connect/discovery stage failed")
	assert.Equal(t, []string{"ListPodSandboxes"}, client.methodNames())
	assert.False(t, observedDeadline.IsZero())
	assert.True(t, observedDeadline.Before(started.Add(criStartupAttemptTimeout)))
	assert.False(t, observedDeadline.After(started.Add(100*time.Millisecond)))

	block = false
	require.NoError(t, executor.StartupEnsure(t.Context()))
	assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
	require.Len(t, recorder.openCalls(), 1)
	assert.Equal(t, "container-1", recorder.openCalls()[0].ContainerID)
	executor.verified.Lock()
	assert.Equal(t, "container-1", executor.verifiedContainerID)
	executor.verified.Unlock()
}

func TestCRILifecycleLogsAndErrorsOmitSensitiveData(t *testing.T) {
	const (
		instanceSentinel = "shell-instance-sentinel"
		envSentinel      = "env-value-sentinel"
		endpointSentinel = "shell-endpoint-value-sentinel"
		urlTokenSentinel = "url-token-sentinel"
		commandSentinel  = "startup-command-sentinel"
		argSentinel      = "startup-arg-sentinel"
		outputSentinel   = "raw-output-sentinel"
	)
	forbidden := []string{
		instanceSentinel,
		envSentinel,
		endpointSentinel,
		urlTokenSentinel,
		commandSentinel,
		argSentinel,
		outputSentinel,
	}
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)

	makeEffective := func(t *testing.T, lifetime time.Duration, conflictPolicy string) config.ShellEffective {
		t.Helper()
		return criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.RuntimeEndpoint = fmt.Sprintf("unix:///tmp/%s", endpointSentinel)
			effective.CRI.InstanceName = instanceSentinel
			effective.CRI.Lifetime = lifetime
			effective.CRI.ConflictPolicy = conflictPolicy
			effective.CRI.Command = []string{commandSentinel}
			effective.CRI.Args = []string{argSentinel}
			effective.CRI.Env = []config.ShellEnvVar{{Name: "API_TOKEN", Value: envSentinel}}
		})
	}

	t.Run("probe open failure redacts configured values and session URLs", func(t *testing.T) {
		effective := makeEffective(t, 0, "Error")
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceSentinel)
		executor.clock = func() time.Time { return now }
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		criLifecycleTestWireRunning(client, executor, instanceSentinel, now.Add(-time.Minute))
		recorder.setOpenHook(func(context.Context, string, []string) error {
			return fmt.Errorf(
				"streaming listener failed for http://127.0.0.1:43210/exec/session?token=%s with %s at %s using %s %s",
				urlTokenSentinel,
				envSentinel,
				endpointSentinel,
				commandSentinel,
				argSentinel,
			)
		})
		logs := criLifecycleTestCaptureLogs(t)
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		for _, value := range forbidden {
			assert.NotContains(t, err.Error(), value)
		}
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "probe", "failed"))
		criLifecycleTestAssertLogsClean(t, logs, forbidden...)
	})

	t.Run("conflict failure logs structured events without configuration values", func(t *testing.T) {
		effective := makeEffective(t, 0, "Error")
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceSentinel)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{
				criLifecycleTestSandbox("sandbox-1", instanceSentinel),
				criLifecycleTestSandbox("sandbox-2", instanceSentinel),
			}, nil
		}
		logs := criLifecycleTestCaptureLogs(t)
		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		for _, value := range forbidden {
			assert.NotContains(t, err.Error(), value)
		}
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "conflict", "detected"))
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "conflict", "blocked"))
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "recovery", "failed"))
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "startup", "failed"))
		criLifecycleTestAssertLogsClean(t, logs, forbidden...)
	})

	t.Run("expiry recovery and execution stream failure logs and errors omit data", func(t *testing.T) {
		effective := makeEffective(t, time.Second, "Error")
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceSentinel)
		executor.clock = func() time.Time { return now }
		hash := executor.model.ConfigHash()
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)

		var stateMu sync.Mutex
		currentContainer := "container-1"
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceSentinel)}, nil
		}
		client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
			return &runtimeapi.PodSandboxStatus{Id: "sandbox-1", State: runtimeapi.PodSandboxState_SANDBOX_READY}, nil
		}
		client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
			stateMu.Lock()
			id := currentContainer
			stateMu.Unlock()
			return []*runtimeapi.Container{criLifecycleTestExpectedContainer(id, instanceSentinel)}, nil
		}
		client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
			startedAt := now.Add(-2 * time.Second)
			if id == "container-2" {
				startedAt = now
			}
			return criLifecycleTestContainerStatus(
				id,
				hash,
				runtimeapi.ContainerState_CONTAINER_RUNNING,
				startedAt,
			), nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			stateMu.Lock()
			currentContainer = "container-2"
			stateMu.Unlock()
			return "container-2", nil
		}
		recorder.setStreamHook(func(
			_ context.Context,
			open criLifecycleTestOpenCall,
			stdout io.Writer,
			stderr io.Writer,
		) StreamOutcome {
			if open.command() == "true" {
				return StreamOutcome{Established: true}
			}
			_, _ = io.WriteString(stdout, outputSentinel)
			_, _ = io.WriteString(stderr, outputSentinel)
			return StreamOutcome{
				Established: true,
				Err: fmt.Errorf(
					"stream failed while %s at %s with %s and %s using %s %s",
					outputSentinel,
					endpointSentinel,
					envSentinel,
					urlTokenSentinel,
					commandSentinel,
					argSentinel,
				),
			}
		})

		logs := criLifecycleTestCaptureLogs(t)
		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "recovery", "expired"))
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "recovery", "removed"))
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "recovery", "recreated"))
		assert.True(t, criLifecycleTestLogHasStageOutcome(logs, "startup", "success"))
		criLifecycleTestAssertLogsClean(t, logs, forbidden...)

		_, err := executor.Execute(t.Context(), Request{
			Command: "user-command",
			Shell:   effective.Shell,
			Timeout: effective.Timeout,
		})
		require.Error(t, err)
		for _, value := range forbidden {
			assert.NotContains(t, err.Error(), value)
		}
		assert.Contains(t, err.Error(), "outcome is unknown")
		assert.Contains(t, err.Error(), "not replayed")
		assert.Contains(t, err.Error(), "may have run or may still be running")
		criLifecycleTestAssertLogsClean(t, logs, forbidden...)
	})
}

func TestCRIDiscoveryMalformedSandboxListingRejectsWithoutMutation(t *testing.T) {
	const instanceName = "bot-123"

	cases := []struct {
		name      string
		sandboxes func() []*runtimeapi.PodSandbox
	}{
		{
			name: "nil entry",
			sandboxes: func() []*runtimeapi.PodSandbox {
				return []*runtimeapi.PodSandbox{nil}
			},
		},
		{
			name: "empty sandbox id",
			sandboxes: func() []*runtimeapi.PodSandbox {
				return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("", instanceName)}
			},
		},
		{
			name: "wrong managed-by label",
			sandboxes: func() []*runtimeapi.PodSandbox {
				labels := ownershipLabels(instanceName)
				labels[managedByLabelKey] = "unrelated-owner"
				return []*runtimeapi.PodSandbox{{Id: "sandbox-1", Labels: labels}}
			},
		},
		{
			name: "wrong component label",
			sandboxes: func() []*runtimeapi.PodSandbox {
				labels := ownershipLabels(instanceName)
				labels[componentLabelKey] = "another-component"
				return []*runtimeapi.PodSandbox{{Id: "sandbox-1", Labels: labels}}
			},
		},
		{
			name: "wrong instance label",
			sandboxes: func() []*runtimeapi.PodSandbox {
				labels := ownershipLabels(instanceName)
				labels[instanceLabelKey] = "other-instance"
				return []*runtimeapi.PodSandbox{{Id: "sandbox-1", Labels: labels}}
			},
		},
		{
			name: "unrelated labels only",
			sandboxes: func() []*runtimeapi.PodSandbox {
				return []*runtimeapi.PodSandbox{{
					Id:     "sandbox-1",
					Labels: map[string]string{"app": "other"},
				}}
			},
		},
		{
			name: "owned and foreign sandboxes in same listing",
			sandboxes: func() []*runtimeapi.PodSandbox {
				return []*runtimeapi.PodSandbox{
					criLifecycleTestSandbox("sandbox-1", instanceName),
					criLifecycleTestSandbox("sandbox-2", "other-instance"),
				}
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			hostPath := filepath.Join(t.TempDir(), "volume")
			effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
				effective.CRI.ConflictPolicy = "Recreate"
				effective.CRI.Volumes = []config.ShellVolume{{
					Name:     "work",
					HostPath: config.ShellHostPath{Path: hostPath, Type: workloadHostPathTypeDirectoryOrCreate},
				}}
				effective.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "work", MountPath: "/work"}}
			})
			client := &criLifecycleTestClient{}
			executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
			recorder := newCRILifecycleTestStreamRecorder()
			recorder.install(executor)
			client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
				return tc.sandboxes(), nil
			}

			discovery := executor.Discover(t.Context())
			assert.Equal(t, criStatusUnavailable, discovery.Status)
			assert.False(t, discovery.RecreationPending)
			require.Error(t, discovery.Err)
			assert.Contains(t, discovery.Err.Error(), "validating owned shell sandboxes")
			assert.Contains(t, discovery.Err.Error(), "ownership labels")
			assert.Contains(t, discovery.Err.Error(), "no mutation was attempted")
			assert.Contains(t, discovery.Details, "malformed or foreign ownership metadata")
			_, statErr := os.Stat(hostPath)
			assert.ErrorIs(t, statErr, os.ErrNotExist)

			err := executor.StartupEnsure(t.Context())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "validating owned shell sandboxes")
			assert.Contains(t, err.Error(), "no mutation was attempted")
			assert.Contains(t, err.Error(), "retry")
			assert.Equal(t, []string{"ListPodSandboxes", "ListPodSandboxes"}, client.methodNames())
			assert.Empty(t, recorder.openCalls())
			_, statErr = os.Stat(hostPath)
			assert.ErrorIs(t, statErr, os.ErrNotExist)
		})
	}
}

func TestCRIDiscoveryMalformedContainerListingRejectsWithoutMutation(t *testing.T) {
	const instanceName = "bot-123"

	cases := []struct {
		name       string
		containers func() []*runtimeapi.Container
	}{
		{
			name: "nil container",
			containers: func() []*runtimeapi.Container {
				return []*runtimeapi.Container{nil}
			},
		},
		{
			name: "empty container id",
			containers: func() []*runtimeapi.Container {
				container := criLifecycleTestExpectedContainer("", instanceName)
				return []*runtimeapi.Container{container}
			},
		},
		{
			name: "empty pod sandbox id",
			containers: func() []*runtimeapi.Container {
				container := criLifecycleTestExpectedContainer("container-1", instanceName)
				container.PodSandboxId = ""
				return []*runtimeapi.Container{container}
			},
		},
		{
			name: "mismatched pod sandbox id",
			containers: func() []*runtimeapi.Container {
				container := criLifecycleTestExpectedContainer("container-1", instanceName)
				container.PodSandboxId = "sandbox-other"
				return []*runtimeapi.Container{container}
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
				effective.CRI.ConflictPolicy = "Recreate"
			})
			client := &criLifecycleTestClient{}
			executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
			recorder := newCRILifecycleTestStreamRecorder()
			recorder.install(executor)
			client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
				return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceName)}, nil
			}
			client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
				return &runtimeapi.PodSandboxStatus{
					Id:       "sandbox-1",
					Metadata: criLifecycleTestSandboxMetadata(instanceName),
					State:    runtimeapi.PodSandboxState_SANDBOX_READY,
				}, nil
			}
			client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
				return tc.containers(), nil
			}

			discovery := executor.Discover(t.Context())
			assert.Equal(t, criStatusUnavailable, discovery.Status)
			assert.False(t, discovery.RecreationPending)
			require.Error(t, discovery.Err)
			assert.Contains(t, discovery.Err.Error(), "validating containers")
			assert.Contains(t, discovery.Err.Error(), "no mutation was attempted")
			assert.Contains(t, discovery.Details, "malformed container metadata")

			err := executor.StartupEnsure(t.Context())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "validating containers")
			assert.Contains(t, err.Error(), "no mutation was attempted")
			assert.Zero(t, client.callCount("RunPodSandbox"))
			assert.Zero(t, client.callCount("CreateContainer"))
			assert.Zero(t, client.callCount("StartContainer"))
			assert.Zero(t, client.callCount("RemoveContainer"))
			assert.Zero(t, client.callCount("RemovePodSandbox"))
			assert.Empty(t, recorder.openCalls())
		})
	}
}

func TestCRIDiscoveryAllowsExtraSandboxLabels(t *testing.T) {
	const instanceName = "bot-123"
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
	effective := criLifecycleTestEffective(t, nil)
	client := &criLifecycleTestClient{}
	executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
	executor.clock = func() time.Time { return now }
	recorder := newCRILifecycleTestStreamRecorder()
	recorder.install(executor)
	criLifecycleTestWireRunning(client, executor, instanceName, now.Add(-time.Minute))
	client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
		labels := ownershipLabels(instanceName)
		labels["unrelated"] = "extra"
		return []*runtimeapi.PodSandbox{{Id: "sandbox-1", Labels: labels}}, nil
	}

	discovery := executor.Discover(t.Context())
	assert.Equal(t, criStatusRunning, discovery.Status)
	assert.False(t, discovery.RecreationPending)
	assert.Nil(t, discovery.Err)
	assert.Equal(t, "sandbox-1", discovery.SandboxID)
	assert.Equal(t, "container-1", discovery.ContainerID)
	assert.Zero(t, client.callCount("RemovePodSandbox"))
	assert.Zero(t, client.callCount("RunPodSandbox"))
	assert.Zero(t, client.callCount("RemoveContainer"))
	assert.Zero(t, client.callCount("CreateContainer"))
	assert.Zero(t, client.callCount("StartContainer"))

	require.NoError(t, executor.StartupEnsure(t.Context()))
	assert.Len(t, recorder.opensForCommand("true"), 1)
	executor.verified.Lock()
	assert.Equal(t, "container-1", executor.verifiedContainerID)
	executor.verified.Unlock()
	assert.Zero(t, client.callCount("RemovePodSandbox"))
	assert.Zero(t, client.callCount("RunPodSandbox"))
	assert.Zero(t, client.callCount("RemoveContainer"))
	assert.Zero(t, client.callCount("CreateContainer"))
	assert.Zero(t, client.callCount("StartContainer"))
}

func TestCRIGuardWaiterFailurePreservesVerifiedContainer(t *testing.T) {
	const instanceName = "bot-123"
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)

	t.Run("canceled guard waiter preserves verified state", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		executor.clock = func() time.Time { return now }
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		criLifecycleTestWireRunning(client, executor, instanceName, now.Add(-time.Minute))

		require.NoError(t, executor.StartupEnsure(t.Context()))
		require.Len(t, recorder.opensForCommand("true"), 1)
		executor.verified.Lock()
		assert.Equal(t, "container-1", executor.verifiedContainerID)
		executor.verified.Unlock()

		entered := make(chan struct{})
		release := make(chan struct{})
		var enteredOnce sync.Once
		client.listPodSandboxes = func(ctx context.Context, _ map[string]string) ([]*runtimeapi.PodSandbox, error) {
			enteredOnce.Do(func() { close(entered) })
			select {
			case <-release:
			case <-ctx.Done():
				return nil, ctx.Err()
			}
			return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceName)}, nil
		}

		holderDone := make(chan error, 1)
		go func() {
			holderDone <- executor.StartupEnsure(t.Context())
		}()
		criLifecycleTestWaitClosed(t, entered, "holder ensure to enter discovery")

		canceledCtx, cancel := context.WithCancel(t.Context())
		cancel()
		err := executor.StartupEnsure(canceledCtx)
		require.Error(t, err)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Contains(t, err.Error(), "single-flight recovery guard")
		assert.Contains(t, err.Error(), "made no CRI calls")
		assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
		executor.verified.Lock()
		assert.Equal(t, "container-1", executor.verifiedContainerID)
		executor.verified.Unlock()

		close(release)
		require.NoError(t, criLifecycleTestWaitValue(t, holderDone))
		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Len(t, recorder.opensForCommand("true"), 1)
		assert.Equal(t, 3, client.callCount("ListPodSandboxes"))
		executor.verified.Lock()
		assert.Equal(t, "container-1", executor.verifiedContainerID)
		executor.verified.Unlock()
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("identity unavailable does not clear preexisting verified state", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, "")
		executor.verifiedContainerID = "container-1"

		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.Contains(t, err.Error(), "instanceName")
		executor.verified.Lock()
		assert.Equal(t, "container-1", executor.verifiedContainerID)
		executor.verified.Unlock()
		assert.Empty(t, client.callsSnapshot())
	})
}
