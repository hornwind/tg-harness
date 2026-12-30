package shell

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zaptest/observer"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

func criPruneTestLogText(logs *observer.ObservedLogs) string {
	var text strings.Builder
	for _, entry := range logs.All() {
		text.WriteString(criLifecycleTestLogText(entry))
		text.WriteByte('\n')
	}
	return text.String()
}

func TestCRIPruneInventoryAndRetry(t *testing.T) {
	logs := criLifecycleTestCaptureLogs(t)
	cfg := config.ShellSnapshot{
		CRI: &config.ShellGlobalCRI{InstanceName: "workspace"},
		Environments: map[string]config.ShellEffective{
			"active":    {Runtime: "cri"},
			"converted": {Runtime: "host"},
		},
	}
	sandboxes := []*runtimeapi.PodSandbox{
		{Id: "keep-cri", Labels: environmentLabels("workspace", "active")},
		{Id: "keep-instance", Labels: environmentLabels("other-instance", "retired")},
		{Id: "keep-unconfirmed", Labels: map[string]string{instanceLabelKey: "workspace"}},
		{Id: "remove-first", Labels: environmentLabels("workspace", "retired")},
		{Id: "retry-later", Labels: ownershipLabels("workspace")},
		{Id: "remove-converted", Labels: environmentLabels("workspace", "converted")},
	}
	removed := make(map[string]bool)
	fail := true
	cause := errors.New("temporary runtime failure")
	client := &criLifecycleTestClient{
		listPodSandboxes: func(_ context.Context, labels map[string]string) ([]*runtimeapi.PodSandbox, error) {
			require.Equal(t, ownershipLabels("workspace"), labels)
			var remaining []*runtimeapi.PodSandbox
			for _, sandbox := range sandboxes {
				if !removed[sandbox.GetId()] {
					remaining = append(remaining, sandbox)
				}
			}
			return remaining, nil
		},
		listContainers: func(_ context.Context, id string) ([]*runtimeapi.Container, error) {
			return []*runtimeapi.Container{{Id: "foreign-member", PodSandboxId: id}}, nil
		},
		removePodSandbox: func(_ context.Context, id string) error {
			if fail && id == "retry-later" {
				return cause
			}
			removed[id] = true
			return nil
		},
	}
	require.NoError(t, prepareCRI(t.Context(), client, cfg, nil))
	require.Equal(t, []string{"ListPodSandboxes"}, client.methodNames())
	text := criPruneTestLogText(logs)
	require.Contains(t, text, "remove-first")
	require.Contains(t, text, "retry-later")
	require.Contains(t, text, "remove-converted")
	require.NotContains(t, text, "keep-")

	cfg.CRI.PruneUnconfiguredEnvironments = true
	err := prepareCRI(t.Context(), client, cfg, nil)
	require.ErrorIs(t, err, cause)
	require.ErrorContains(t, err, "retry-later")
	require.Equal(t, map[string]bool{"remove-first": true, "remove-converted": true}, removed)
	require.Len(t, client.callsByName("RemovePodSandbox"), 3)
	require.Zero(t, client.callCount("RemoveContainer"))

	fail = false
	delete(cfg.Environments, "active")
	require.NoError(t, prepareCRI(t.Context(), client, cfg, nil))
	require.Equal(t, map[string]bool{
		"remove-first": true, "retry-later": true, "remove-converted": true, "keep-cri": true,
	}, removed)
	require.Len(t, client.callsByName("RemovePodSandbox"), 5)
}

func TestCRIPruneChecksAllHostPathsBeforeRemoval(t *testing.T) {
	root := t.TempDir()
	alias := filepath.Join(t.TempDir(), "alias")
	require.NoError(t, os.Symlink(root, alias))
	cfg := config.ShellSnapshot{
		CRI: &config.ShellGlobalCRI{InstanceName: "workspace", EmptyDirRoot: root, PruneUnconfiguredEnvironments: true},
		Environments: map[string]config.ShellEffective{
			"temporary": {Runtime: "cri", CRI: config.ShellCRIEffective{Volumes: []config.ShellVolume{
				{Name: "tmp", EmptyDir: &config.ShellEmptyDir{}},
			}}},
			"storage": {Runtime: "cri", CRI: config.ShellCRIEffective{Volumes: []config.ShellVolume{
				{Name: "data", HostPath: config.ShellHostPath{Path: filepath.Join(alias, "missing-parent", "data")}},
			}}},
		},
	}
	client := &criLifecycleTestClient{listPodSandboxes: func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
		return []*runtimeapi.PodSandbox{{Id: "retired", Labels: ownershipLabels("workspace")}}, nil
	}}
	err := prepareCRI(t.Context(), client, cfg, criHostPaths(cfg.Environments, cfg.CRI.RuntimeEndpoint))
	require.ErrorContains(t, err, "shell.environments.storage.cri.volumes[0].hostPath.path")
	require.Equal(t, []string{"ListPodSandboxes"}, client.methodNames())
	entries, err := os.ReadDir(root)
	require.NoError(t, err)
	require.Empty(t, entries)
}

func TestCRIPruneOnlyRetiresConfirmedOwnedGenerations(t *testing.T) {
	logs := criLifecycleTestCaptureLogs(t)
	cri := &config.ShellGlobalCRI{RuntimeEndpoint: "unix:///runtime", InstanceName: "workspace", EmptyDirRoot: t.TempDir(), PruneUnconfiguredEnvironments: true}
	require.NoError(t, os.Chmod(cri.EmptyDirRoot, 0o700))
	cfg := config.ShellSnapshot{CRI: cri, Environments: map[string]config.ShellEffective{"local": {Runtime: "host"}}}
	location := newEmptyDirLocation(cri.EmptyDirRoot, cri.RuntimeEndpoint, cri.InstanceName, "retired")
	require.NoError(t, location.checkParent())
	parent := filepath.Join(location.root, location.parent)
	generation := func(name string) string {
		t.Helper()
		path := filepath.Join(parent, name)
		require.NoError(t, os.Mkdir(path, 0o700))
		return path
	}
	owned := generation("work-1")
	foreign := generation("work-2")
	missingFingerprint := generation("work-3")
	changedRoot := generation("work-4")
	ambiguous := generation("work-6")
	persistent := t.TempDir()
	symlink := filepath.Join(parent, "work-5")
	require.NoError(t, os.Symlink(persistent, symlink))
	sentinel := filepath.Join(persistent, "keep")
	require.NoError(t, os.WriteFile(sentinel, []byte("data"), 0o600))

	member := func(id, environment, basename, fingerprint string) *runtimeapi.Container {
		return &runtimeapi.Container{
			Id: id, PodSandboxId: "sandbox-1",
			Labels:   environmentLabels(cri.InstanceName, environment),
			Metadata: &runtimeapi.ContainerMetadata{Name: containerName},
			Annotations: map[string]string{
				emptyDirAnnotationKey: basename, emptyDirRootAnnotationKey: fingerprint,
			},
		}
	}
	members := []*runtimeapi.Container{
		member("owned", "retired", "work-1", location.fingerprint()),
		member("foreign", "other", "work-2", location.fingerprint()),
		member("missing-fingerprint", "retired", "work-3", ""),
		member("changed-root", "retired", "work-4", "different-root"),
		member("symlink", "retired", "work-5", location.fingerprint()),
		member("unsafe-name", "retired", persistent, location.fingerprint()),
		member("duplicate", "retired", "work-6", location.fingerprint()),
		member("duplicate", "other", "work-7", location.fingerprint()),
	}
	client := &criLifecycleTestClient{
		listPodSandboxes: func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{{Id: "sandbox-1", Labels: environmentLabels(cri.InstanceName, "retired")}}, nil
		},
		listContainers: func(context.Context, string) ([]*runtimeapi.Container, error) {
			return members, nil
		},
		containerStatus: func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
			for _, member := range members {
				if member.Id == id {
					return &runtimeapi.ContainerStatus{
						Id: id, Labels: member.Labels, Metadata: member.Metadata, Annotations: member.Annotations,
					}, nil
				}
			}
			return nil, errors.New("unknown container")
		},
		removePodSandbox: func(context.Context, string) error { return errors.New("runtime deadline") },
	}
	require.ErrorContains(t, prepareCRI(t.Context(), client, cfg, nil), "runtime deadline")
	require.DirExists(t, owned)

	client.removePodSandbox = nil
	originalRoot := cri.EmptyDirRoot
	cri.EmptyDirRoot = ""
	require.NoError(t, prepareCRI(t.Context(), client, cfg, nil))
	require.DirExists(t, owned)
	cri.EmptyDirRoot = filepath.Join(originalRoot, "missing")
	missing := newEmptyDirLocation(cri.EmptyDirRoot, cri.RuntimeEndpoint, cri.InstanceName, "retired")
	members[0].Annotations[emptyDirRootAnnotationKey] = missing.fingerprint()
	require.NoError(t, prepareCRI(t.Context(), client, cfg, nil))
	require.NoDirExists(t, cri.EmptyDirRoot)
	require.DirExists(t, owned)

	cri.EmptyDirRoot = originalRoot
	members[0].Annotations[emptyDirRootAnnotationKey] = location.fingerprint()
	require.NoError(t, prepareCRI(t.Context(), client, cfg, nil))
	require.NoDirExists(t, owned)
	for _, path := range []string{foreign, missingFingerprint, changedRoot, ambiguous} {
		require.DirExists(t, path)
	}
	target, err := os.Readlink(symlink)
	require.NoError(t, err)
	require.Equal(t, persistent, target)
	require.FileExists(t, sentinel)
	require.Contains(t, criPruneTestLogText(logs), "manual cleanup")
}

func TestCRIPruneRetainsEmptyDirWhenContainerStatusIsUncertain(t *testing.T) {
	tests := []struct {
		name        string
		change      func(*runtimeapi.ContainerStatus)
		statusError error
	}{
		{
			name: "different generation",
			change: func(status *runtimeapi.ContainerStatus) {
				status.Annotations[emptyDirAnnotationKey] = "work-2"
			},
		},
		{
			name: "missing fingerprint",
			change: func(status *runtimeapi.ContainerStatus) {
				delete(status.Annotations, emptyDirRootAnnotationKey)
			},
		},
		{
			name: "different ownership",
			change: func(status *runtimeapi.ContainerStatus) {
				status.Labels[environmentLabelKey] = "other"
			},
		},
		{
			name: "missing labels",
			change: func(status *runtimeapi.ContainerStatus) {
				status.Labels = nil
			},
		},
		{
			name: "different ID",
			change: func(status *runtimeapi.ContainerStatus) {
				status.Id = "other"
			},
		},
		{
			name: "different container name",
			change: func(status *runtimeapi.ContainerStatus) {
				status.Metadata = &runtimeapi.ContainerMetadata{Name: "other"}
			},
		},
		{
			name:        "lookup failed",
			statusError: errors.New("status unavailable"),
		},
		{name: "missing response"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logs := criLifecycleTestCaptureLogs(t)
			cri := &config.ShellGlobalCRI{RuntimeEndpoint: "unix:///runtime", InstanceName: "workspace", EmptyDirRoot: t.TempDir(), PruneUnconfiguredEnvironments: true}
			require.NoError(t, os.Chmod(cri.EmptyDirRoot, 0o700))
			cfg := config.ShellSnapshot{CRI: cri, Environments: map[string]config.ShellEffective{"local": {Runtime: "host"}}}
			location := newEmptyDirLocation(cri.EmptyDirRoot, cri.RuntimeEndpoint, cri.InstanceName, "retired")
			require.NoError(t, location.checkParent())
			generation := filepath.Join(location.root, location.parent, "work-1")
			require.NoError(t, os.Mkdir(generation, 0o700))

			labels := environmentLabels(cri.InstanceName, "retired")
			annotations := func() map[string]string {
				return map[string]string{
					emptyDirAnnotationKey: "work-1", emptyDirRootAnnotationKey: location.fingerprint(),
				}
			}
			member := &runtimeapi.Container{
				Id: "member", PodSandboxId: "sandbox-1", Labels: labels,
				Metadata: &runtimeapi.ContainerMetadata{Name: containerName}, Annotations: annotations(),
			}
			client := &criLifecycleTestClient{
				listPodSandboxes: func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
					return []*runtimeapi.PodSandbox{{Id: member.PodSandboxId, Labels: labels}}, nil
				},
				listContainers: func(context.Context, string) ([]*runtimeapi.Container, error) {
					return []*runtimeapi.Container{member}, nil
				},
				containerStatus: func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
					require.Equal(t, member.Id, id)
					if tt.change == nil {
						return nil, tt.statusError
					}
					status := &runtimeapi.ContainerStatus{
						Id: id, Labels: environmentLabels(cri.InstanceName, "retired"),
						Metadata: member.Metadata, Annotations: annotations(),
					}
					tt.change(status)
					return status, nil
				},
			}
			require.NoError(t, prepareCRI(t.Context(), client, cfg, nil))
			require.DirExists(t, generation)
			require.Equal(t, []string{"ListPodSandboxes", "ListContainers", "ContainerStatus", "RemovePodSandbox"}, client.methodNames())
			require.Contains(t, criPruneTestLogText(logs), "manual cleanup")
		})
	}
}

func TestCRIPruneReportsConfirmedDiskCleanupFailure(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("requires an unprivileged user to verify deletion failure")
	}
	logs := criLifecycleTestCaptureLogs(t)
	cri := &config.ShellGlobalCRI{RuntimeEndpoint: "unix:///runtime", InstanceName: "workspace", EmptyDirRoot: t.TempDir(), PruneUnconfiguredEnvironments: true}
	require.NoError(t, os.Chmod(cri.EmptyDirRoot, 0o700))
	cfg := config.ShellSnapshot{CRI: cri, Environments: map[string]config.ShellEffective{"local": {Runtime: "host"}}}
	location := newEmptyDirLocation(cri.EmptyDirRoot, cri.RuntimeEndpoint, cri.InstanceName, "retired")
	require.NoError(t, location.checkParent())
	generation := filepath.Join(location.root, location.parent, "work-1")
	require.NoError(t, os.Mkdir(generation, 0o700))
	blocked := filepath.Join(generation, "protected")
	require.NoError(t, os.Mkdir(blocked, 0o700))
	require.NoError(t, os.WriteFile(filepath.Join(blocked, "keep"), []byte("data"), 0o600))
	require.NoError(t, os.Chmod(blocked, 0o000))
	t.Cleanup(func() { _ = os.Chmod(blocked, 0o700) })

	member := &runtimeapi.Container{
		Id: "owned", PodSandboxId: "sandbox-1",
		Labels:   environmentLabels(cri.InstanceName, "retired"),
		Metadata: &runtimeapi.ContainerMetadata{Name: containerName},
		Annotations: map[string]string{
			emptyDirAnnotationKey: "work-1", emptyDirRootAnnotationKey: location.fingerprint(),
		},
	}
	client := &criLifecycleTestClient{
		listPodSandboxes: func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{
				{Id: "sandbox-1", Labels: environmentLabels(cri.InstanceName, "retired")},
				{Id: "sandbox-2", Labels: ownershipLabels(cri.InstanceName)},
			}, nil
		},
		listContainers: func(context.Context, string) ([]*runtimeapi.Container, error) {
			return []*runtimeapi.Container{member}, nil
		},
		containerStatus: func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
			require.Equal(t, member.Id, id)
			return &runtimeapi.ContainerStatus{
				Id: id, Labels: member.Labels, Metadata: member.Metadata, Annotations: member.Annotations,
			}, nil
		},
	}
	err := prepareCRI(t.Context(), client, cfg, nil)
	require.ErrorContains(t, err, "sandbox-1")
	require.ErrorContains(t, err, generation)
	require.Contains(t, criPruneTestLogText(logs), "remove the recorded location manually")
	require.Len(t, client.callsByName("RemovePodSandbox"), 2)
}

func TestCRIPruneAmbiguousSandboxIDs(t *testing.T) {
	logs := criLifecycleTestCaptureLogs(t)
	cfg := config.ShellSnapshot{CRI: &config.ShellGlobalCRI{InstanceName: "workspace"}}
	client := &criLifecycleTestClient{
		listPodSandboxes: func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{
				{Labels: environmentLabels("workspace", "missing-id")},
				{Id: "duplicate", Labels: environmentLabels("workspace", "old")},
				{Id: "duplicate", Labels: environmentLabels("other", "old")},
			}, nil
		},
	}
	require.NoError(t, prepareCRI(t.Context(), client, cfg, nil))
	text := criPruneTestLogText(logs)
	require.Contains(t, text, "missing-id")
	require.Contains(t, text, "duplicate")
	cfg.CRI.PruneUnconfiguredEnvironments = true
	err := prepareCRI(t.Context(), client, cfg, nil)
	require.ErrorContains(t, err, "missing-id")
	require.ErrorContains(t, err, "duplicate")
	require.Equal(t, []string{"ListPodSandboxes", "ListPodSandboxes"}, client.methodNames())
}
