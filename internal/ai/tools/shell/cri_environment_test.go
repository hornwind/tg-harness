package shell

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

func TestCRILifecycleIsolatesNamedWorkloads(t *testing.T) {
	const instance = "workspace"
	root := t.TempDir()
	require.NoError(t, os.Chmod(root, 0o700))
	alpha := criLifecycleTestEffective(t, func(e *config.ShellEffective) {
		e.Name = "alpha"
		e.CRI.Lifetime = time.Hour
		e.CRI.ConflictPolicy = "Recreate"
		e.CRI.EmptyDirRoot = root
		e.CRI.Volumes = []config.ShellVolume{{Name: "temp", EmptyDir: &config.ShellEmptyDir{}}}
		e.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "temp", MountPath: "/work"}}
	})
	beta := alpha
	beta.Name = "beta"
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
	sandboxes := []*runtimeapi.PodSandbox{
		{Id: "legacy", Labels: ownershipLabels(instance)},
		{Id: "other-instance", Labels: environmentLabels("other", "alpha")},
	}
	containers := make(map[string]*runtimeapi.Container)
	statuses := make(map[string]*runtimeapi.ContainerStatus)
	withForeignMember := false
	client := &criLifecycleTestClient{
		imageStatus: func(context.Context, string) (*runtimeapi.Image, error) { return &runtimeapi.Image{}, nil },
		listPodSandboxes: func(_ context.Context, labels map[string]string) ([]*runtimeapi.PodSandbox, error) {
			require.Equal(t, instance, labels[instanceLabelKey])
			require.Contains(t, []string{"alpha", "beta"}, labels[environmentLabelKey])
			return sandboxes, nil
		},
		runPodSandbox: func(_ context.Context, cfg *runtimeapi.PodSandboxConfig) (string, error) {
			id := fmt.Sprintf("sandbox-%s", cfg.Labels[environmentLabelKey])
			sandboxes = append(sandboxes, &runtimeapi.PodSandbox{
				Id: id, Metadata: cfg.Metadata, Labels: cfg.Labels, Annotations: cfg.Annotations,
			})
			return id, nil
		},
		podSandboxStatus: func(_ context.Context, id string) (*runtimeapi.PodSandboxStatus, error) {
			for _, sandbox := range sandboxes {
				if sandbox.Id == id && (id == "sandbox-alpha" || id == "sandbox-beta") {
					return &runtimeapi.PodSandboxStatus{
						Id: id, State: runtimeapi.PodSandboxState_SANDBOX_READY,
						Labels: sandbox.Labels, Metadata: sandbox.Metadata, Annotations: sandbox.Annotations,
					}, nil
				}
			}
			return nil, fmt.Errorf("unexpected sandbox status %q", id)
		},
		listContainers: func(_ context.Context, id string) ([]*runtimeapi.Container, error) {
			var result []*runtimeapi.Container
			if member := containers[id]; member != nil {
				result = append(result, member)
			}
			if withForeignMember && id == "sandbox-alpha" {
				result = append(result, &runtimeapi.Container{Id: "foreign-member", PodSandboxId: id})
			}
			return result, nil
		},
		containerStatus: func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
			return statuses[id], nil
		},
		createContainer: func(_ context.Context, sandbox string, cfg *runtimeapi.ContainerConfig, _ *runtimeapi.PodSandboxConfig) (string, error) {
			id := fmt.Sprintf("member-%d", len(statuses)+1)
			containers[sandbox] = &runtimeapi.Container{
				Id: id, PodSandboxId: sandbox, Metadata: cfg.Metadata, Labels: cfg.Labels, Annotations: cfg.Annotations,
			}
			status := criLifecycleTestContainerStatus(id, cfg.Annotations[configHashAnnotationKey], runtimeapi.ContainerState_CONTAINER_RUNNING, now)
			status.Metadata = cfg.Metadata
			status.Labels = cfg.Labels
			status.Annotations = cfg.Annotations
			statuses[id] = status
			return id, nil
		},
		removePodSandbox: func(_ context.Context, id string) error {
			require.Equal(t, "sandbox-alpha", id)
			for i, sandbox := range sandboxes {
				if sandbox.Id == id {
					sandboxes = append(sandboxes[:i], sandboxes[i+1:]...)
					break
				}
			}
			delete(containers, id)
			withForeignMember = false
			return nil
		},
		removeContainer: func(_ context.Context, id string) error {
			require.Equal(t, containers["sandbox-alpha"].Id, id)
			delete(containers, "sandbox-alpha")
			return nil
		},
	}
	newExecutor := func(cfg config.ShellEffective) *criExecutor {
		t.Helper()
		e := criLifecycleTestNewExecutor(t, cfg, client, instance)
		e.clock = func() time.Time { return now }
		newCRILifecycleTestStreamRecorder().install(e)
		return e
	}
	first, second := newExecutor(alpha), newExecutor(beta)
	require.Equal(t, first.model.ConfigHash(), second.model.ConfigHash())
	require.NoError(t, first.StartupEnsure(t.Context()))
	now = now.Add(30 * time.Minute)
	require.NoError(t, second.StartupEnsure(t.Context()))
	runs := client.callsByName("RunPodSandbox")
	require.Len(t, runs, 2)
	require.NotEqual(t, runs[0].RunSandboxConfig.GetMetadata().GetName(), runs[1].RunSandboxConfig.GetMetadata().GetName())
	require.Equal(t, workloadSandboxName("workspace-alpha", "beta"), workloadSandboxName("workspace", "alpha-beta"))
	require.False(t, matchesOwnership(environmentLabels("workspace-alpha", "beta"), environmentLabels("workspace", "alpha-beta")))
	creates := client.callsByName("CreateContainer")
	firstMount := creates[0].ContainerConfig.GetMounts()[0].GetHostPath()
	secondMount := creates[1].ContainerConfig.GetMounts()[0].GetHostPath()
	require.NotEqual(t, firstMount, secondMount)

	alpha.Description = "Changed the operator-facing description"
	alpha.Prewarm = true
	first = newExecutor(alpha)
	require.NoError(t, first.StartupEnsure(t.Context()))
	require.Len(t, client.callsByName("CreateContainer"), 2)
	require.DirExists(t, firstMount)

	now = now.Add(30 * time.Minute)
	require.Equal(t, criStatusExpired, first.Discover(t.Context()).Status)
	require.Equal(t, criStatusRunning, second.Discover(t.Context()).Status)
	require.NoError(t, first.StartupEnsure(t.Context()))
	require.Zero(t, client.callCount("RemovePodSandbox"))
	require.NoDirExists(t, firstMount)
	require.DirExists(t, secondMount)

	withForeignMember = true
	require.Equal(t, criStatusConflict, first.Discover(t.Context()).Status)
	require.Equal(t, criStatusRunning, second.Discover(t.Context()).Status)
	require.NoError(t, first.StartupEnsure(t.Context()))
	require.Equal(t, 1, client.callCount("RemovePodSandbox"))
	require.Equal(t, criStatusRunning, second.Discover(t.Context()).Status)
	require.DirExists(t, secondMount)
}

func TestCRIEnvironmentStatusLabelsMustAgreeWithListing(t *testing.T) {
	const instance = "workspace"
	const environment = "test"
	const sandboxID = "sandbox-1"
	const containerID = "container-1"

	baseEffective := criLifecycleTestEffective(t, func(e *config.ShellEffective) {
		e.Name = environment
	})
	client := &criLifecycleTestClient{}
	executor := criLifecycleTestNewExecutor(t, baseEffective, client, instance)
	sandbox := criLifecycleTestSandbox(sandboxID, instance)
	sandbox.Labels = environmentLabels(instance, environment)
	client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
		return []*runtimeapi.PodSandbox{sandbox}, nil
	}
	client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
		return &runtimeapi.PodSandboxStatus{
			Id:          sandboxID,
			Metadata:    criLifecycleTestSandboxMetadata(instance),
			State:       runtimeapi.PodSandboxState_SANDBOX_READY,
			Labels:      environmentLabels(instance, "other"),
			Annotations: map[string]string{sandboxSeccompKey: "RuntimeDefault"},
		}, nil
	}
	discovery := executor.Discover(t.Context())
	require.Equal(t, criStatusUnavailable, discovery.Status)
	require.ErrorContains(t, discovery.Err, "disagree on environment ownership")

	client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
		return &runtimeapi.PodSandboxStatus{
			Id:          sandboxID,
			Metadata:    criLifecycleTestSandboxMetadata(instance),
			State:       runtimeapi.PodSandboxState_SANDBOX_READY,
			Labels:      environmentLabels(instance, environment),
			Annotations: map[string]string{sandboxSeccompKey: "RuntimeDefault"},
		}, nil
	}
	client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
		return []*runtimeapi.Container{func() *runtimeapi.Container {
			c := criLifecycleTestExpectedContainer(containerID, instance)
			c.Labels = environmentLabels(instance, environment)
			return c
		}()}, nil
	}
	client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
		status := criLifecycleTestContainerStatus(id, executor.model.ConfigHash(), runtimeapi.ContainerState_CONTAINER_RUNNING, testNow())
		status.Labels = environmentLabels(instance, "other")
		return status, nil
	}
	discovery = executor.Discover(t.Context())
	require.Equal(t, criStatusUnavailable, discovery.Status)
	require.ErrorContains(t, discovery.Err, "disagree on environment ownership")
}

func TestCRIEnvironmentRecreateRelistsPerSandboxAndRetainsUncertainEmptyDirs(t *testing.T) {
	logs := criLifecycleTestCaptureLogs(t)
	const instance = "workspace"
	const environment = "alpha"
	root := t.TempDir()
	require.NoError(t, os.Chmod(root, 0o700))
	cfg := criLifecycleTestEffective(t, func(e *config.ShellEffective) {
		e.Name = environment
		e.CRI.ConflictPolicy = "Recreate"
		e.CRI.EmptyDirRoot = root
		e.CRI.Volumes = []config.ShellVolume{{Name: "temp", EmptyDir: &config.ShellEmptyDir{}}}
		e.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "temp", MountPath: "/work"}}
	})
	location := newEmptyDirLocation(root, cfg.CRI.RuntimeEndpoint, instance, environment)
	require.NoError(t, location.checkParent())
	firstStorage := filepath.Join(location.root, location.parent, "work-1")
	secondStorage := filepath.Join(location.root, location.parent, "work-2")
	thirdStorage := filepath.Join(location.root, location.parent, "work-3")
	require.NoError(t, os.Mkdir(firstStorage, 0o700))
	require.NoError(t, os.Mkdir(secondStorage, 0o700))
	require.NoError(t, os.Mkdir(thirdStorage, 0o700))

	sandboxes := []*runtimeapi.PodSandbox{
		{Id: "sandbox-1", Labels: environmentLabels(instance, environment)},
		{Id: "sandbox-2", Labels: environmentLabels(instance, environment)},
		{Id: "sandbox-3", Labels: environmentLabels(instance, environment)},
	}
	generations := map[string]string{"sandbox-1": "work-1", "sandbox-2": "work-2", "sandbox-3": "work-3"}
	member := func(sandboxID string) *runtimeapi.Container {
		container := criLifecycleTestExpectedContainer(sandboxID, instance)
		container.PodSandboxId = sandboxID
		container.Labels = environmentLabels(instance, environment)
		container.Annotations = map[string]string{
			emptyDirAnnotationKey:     generations[sandboxID],
			emptyDirRootAnnotationKey: location.fingerprint(),
		}
		return container
	}
	client := &criLifecycleTestClient{
		imageStatus: func(context.Context, string) (*runtimeapi.Image, error) { return &runtimeapi.Image{}, nil },
		listPodSandboxes: func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return sandboxes, nil
		},
		listContainers: func(_ context.Context, sandboxID string) ([]*runtimeapi.Container, error) {
			containers := []*runtimeapi.Container{member(sandboxID)}
			if sandboxID == "sandbox-2" {
				return containers, errors.New("container listing unavailable")
			}
			return containers, nil
		},
		containerStatus: func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
			container := member(id)
			if id == "sandbox-3" {
				container.Annotations[emptyDirAnnotationKey] = "work-2"
			}
			return &runtimeapi.ContainerStatus{
				Id: id, Labels: container.Labels, Metadata: container.Metadata, Annotations: container.Annotations,
			}, nil
		},
		removePodSandbox: func(_ context.Context, id string) error {
			for i, sandbox := range sandboxes {
				if sandbox.Id == id {
					sandboxes = append(sandboxes[:i], sandboxes[i+1:]...)
					break
				}
			}
			return nil
		},
	}
	executor := criLifecycleTestNewExecutor(t, cfg, client, instance)
	newCRILifecycleTestStreamRecorder().install(executor)
	require.NoError(t, executor.StartupEnsure(t.Context()))

	listed := client.callsByName("ListContainers")
	removed := client.callsByName("RemovePodSandbox")
	require.Len(t, listed, 3)
	require.Len(t, removed, len(listed))
	for i, id := range []string{"sandbox-1", "sandbox-2", "sandbox-3"} {
		assert.Equal(t, id, listed[i].SandboxID)
		assert.Equal(t, id, removed[i].SandboxID)
	}
	require.NoDirExists(t, firstStorage)
	assert.DirExists(t, secondStorage)
	assert.DirExists(t, thirdStorage)
	statuses := client.callsByName("ContainerStatus")
	require.Len(t, statuses, 2)
	assert.Equal(t, "sandbox-1", statuses[0].ContainerID)
	assert.Equal(t, "sandbox-3", statuses[1].ContainerID)
	text := criPruneTestLogText(logs)
	assert.Contains(t, text, "could not inspect retired emptyDir annotations")
	assert.Contains(t, text, "emptyDir annotations disagree")
	assert.Contains(t, text, "manual cleanup")
	assert.Contains(t, text, "sandbox-2")
	assert.Contains(t, text, "sandbox-3")
}

func TestCRIEnvironmentLifecycleGuardsAreIndependent(t *testing.T) {
	const instance = "workspace"
	alpha := criLifecycleTestEffective(t, func(e *config.ShellEffective) {
		e.Name = "alpha"
	})
	beta := alpha
	beta.Name = "beta"

	alphaStarted := make(chan struct{})
	alphaRelease := make(chan struct{})
	client := &criLifecycleTestClient{
		imageStatus: func(context.Context, string) (*runtimeapi.Image, error) { return &runtimeapi.Image{}, nil },
	}
	client.listPodSandboxes = func(ctx context.Context, labels map[string]string) ([]*runtimeapi.PodSandbox, error) {
		if labels[environmentLabelKey] == "alpha" {
			close(alphaStarted)
			select {
			case <-alphaRelease:
			case <-ctx.Done():
				return nil, ctx.Err()
			}
		}
		return nil, nil
	}
	alphaExecutor := criLifecycleTestNewExecutor(t, alpha, client, instance)
	betaExecutor := criLifecycleTestNewExecutor(t, beta, client, instance)
	newCRILifecycleTestStreamRecorder().install(alphaExecutor)
	newCRILifecycleTestStreamRecorder().install(betaExecutor)

	alphaDone := make(chan error, 1)
	go func() { alphaDone <- alphaExecutor.StartupEnsure(t.Context()) }()
	criLifecycleTestWaitClosed(t, alphaStarted, "alpha lifecycle to block in discovery")
	require.NoError(t, betaExecutor.StartupEnsure(t.Context()))
	assert.Equal(t, 1, client.callCount("RunPodSandbox"))
	close(alphaRelease)
	require.NoError(t, criLifecycleTestWaitValue(t, alphaDone))
	assert.Equal(t, 2, client.callCount("RunPodSandbox"))
}
