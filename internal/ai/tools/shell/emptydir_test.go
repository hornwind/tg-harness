package shell

import (
	"context"
	"crypto/sha256"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

func TestEmptyDirLifecycle(t *testing.T) {
	root := filepath.Join(t.TempDir(), "storage")
	persistent := t.TempDir()
	cfg := criLifecycleTestEffective(t, func(c *config.ShellEffective) {
		c.CRI.EmptyDirRoot = root
		c.CRI.Volumes = []config.ShellVolume{
			{Name: "../../scratch", EmptyDir: &config.ShellEmptyDir{}},
			{Name: "other", EmptyDir: &config.ShellEmptyDir{}},
			{Name: "data", HostPath: config.ShellHostPath{Path: persistent, Type: "Directory"}},
		}
		c.CRI.VolumeMounts = []config.ShellVolumeMount{
			{Name: "../../scratch", MountPath: "/tmp"},
			{Name: "../../scratch", MountPath: "/same", ReadOnly: true},
			{Name: "other", MountPath: "/work"},
			{Name: "data", MountPath: "/data"},
		}
	})
	client := &criLifecycleTestClient{
		imageStatus: func(context.Context, string) (*runtimeapi.Image, error) { return &runtimeapi.Image{}, nil },
	}
	create := func(instance string) string {
		t.Helper()
		e := criLifecycleTestNewExecutor(t, cfg, client, instance)
		newCRILifecycleTestStreamRecorder().install(e)
		require.NoError(t, e.StartupEnsure(t.Context()))
		calls := client.callsByName("CreateContainer")
		mounts := calls[len(calls)-1].ContainerConfig.Mounts
		require.Len(t, mounts, 4)
		require.Equal(t, mounts[0].HostPath, mounts[1].HostPath)
		require.True(t, mounts[1].Readonly)
		require.NotEqual(t, mounts[0].HostPath, mounts[2].HostPath)
		require.Equal(t, persistent, mounts[3].HostPath)
		rel, err := filepath.Rel(root, mounts[0].HostPath)
		require.NoError(t, err)
		require.True(t, filepath.IsLocal(rel))
		info, err := buildCRIInfoDocument(cfg, nil, criDiscovery{})
		require.NoError(t, err)
		require.Empty(t, info.Mounts[0].HostPath)
		require.True(t, info.Mounts[0].EmptyDir)
		return mounts[0].HostPath
	}
	first := create("first")
	marker := filepath.Join(persistent, "keep")
	require.NoError(t, os.WriteFile(marker, []byte("data"), 0o600))
	require.NoError(t, os.Symlink(persistent, filepath.Join(first, "link")))
	other := create("second")
	require.DirExists(t, first)
	// Missing discovery is not proof of removal.
	next := create("first")
	require.DirExists(t, first)
	old := client.callsByName("CreateContainer")[0].ContainerConfig
	retireExecutor := criLifecycleTestNewExecutor(t, cfg, client, "first")
	require.NoError(t, retireExecutor.emptyDirs().retire(
		emptyDirAnnotations(old.Annotations),
		retireExecutor.hostPaths,
		retireExecutor.lifecycleLogger("recovery", "removed"),
	))
	require.NotEqual(t, first, next)
	require.NoDirExists(t, first)
	require.DirExists(t, other)
	require.FileExists(t, marker)
	entries, err := os.ReadDir(next)
	require.NoError(t, err)
	require.Empty(t, entries)
	before := workloadTestHash(t, cfg)
	cfg.CRI.EmptyDirRoot = filepath.Join(root, "not-a-directory")
	require.NoError(t, os.WriteFile(cfg.CRI.EmptyDirRoot, []byte("keep"), 0o600))
	require.NotEqual(t, before, workloadTestHash(t, cfg))
	blocked := &criLifecycleTestClient{}
	e := criLifecycleTestNewExecutor(t, cfg, blocked, "first")
	require.ErrorContains(t, e.StartupEnsure(t.Context()), "emptyDirRoot")
	require.Equal(t, []string{"ListPodSandboxes"}, blocked.methodNames())
	require.DirExists(t, next)
	require.FileExists(t, cfg.CRI.EmptyDirRoot)
}

func TestEmptyDirEnvironmentParentAndFingerprint(t *testing.T) {
	const endpoint = "unix:///run/cri-dockerd.sock"
	const instance = "workspace"
	root := "/var/lib/tg-empty"
	location := newEmptyDirLocation(root, endpoint, instance, "alpha")
	digest := sha256.Sum256([]byte(fmt.Sprintf("%s\x00%s\x00%s", endpoint, instance, "alpha")))
	assert.Equal(t, fmt.Sprintf("tg-harness-%x", digest), location.parent)
	assert.Regexp(t, regexp.MustCompile(`^sha256:[0-9a-f]{64}$`), location.fingerprint())
	assert.NotEqual(t, location.fingerprint(), newEmptyDirLocation(filepath.Join(root, "other"), endpoint, instance, "alpha").fingerprint())
	assert.NotEqual(t, location.parent, newEmptyDirLocation(root, endpoint, instance, "beta").parent)
	assert.NotEqual(t, location.parent, newEmptyDirLocation(root, endpoint, "other-instance", "alpha").parent)
	assert.NotEqual(t, location.parent, newEmptyDirLocation(root, "unix:///run/other.sock", instance, "alpha").parent)
}

func TestEmptyDirRejectsOverlappingHostPath(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "empty")
	require.NoError(t, os.Mkdir(root, 0o700))
	alias := filepath.Join(base, "alias")
	require.NoError(t, os.Symlink(root, alias))
	for _, host := range []string{base, root, alias, filepath.Join(alias, "new")} {
		e := &criExecutor{effective: config.ShellEffective{CRI: config.ShellCRIEffective{EmptyDirRoot: root}}, hostPaths: []criHostPath{{configPath: "shell.environments.test.cri.volumes[0].hostPath.path", path: host}}}
		require.ErrorContains(t, e.checkEmptyDirRoot(), "overlap")
		require.NoDirExists(t, filepath.Join(root, e.emptyDirs().parent))
	}
}

func TestEmptyDirSeparationChecksAllProtectedPaths(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "empty")
	require.NoError(t, os.Mkdir(root, 0o700))
	alias := filepath.Join(t.TempDir(), "alias")
	require.NoError(t, os.Symlink(root, alias))

	paths := []criHostPath{
		{configPath: "shell.environments.alpha.cri.volumes[0].hostPath.path", path: filepath.Join(root, "data")},
		{configPath: "shell.environments.beta.cri.volumes[0].hostPath.path", path: root},
		{configPath: "shell.environments.gamma.cri.volumes[0].hostPath.path", path: alias},
		{configPath: "shell.environments.delta.cri.volumes[0].hostPath.path", path: filepath.Join(alias, "nested")},
		{configPath: "shell.environments.epsilon.cri.volumes[0].hostPath.path", path: base},
	}
	for _, source := range paths {
		err := checkVolumeSeparation(root, []criHostPath{source})
		require.ErrorContains(t, err, source.configPath)
		require.ErrorContains(t, err, "must not overlap")
	}
	sibling := filepath.Join(base, "empty-sibling")
	require.NoError(t, os.Mkdir(sibling, 0o700))
	require.NoError(t, checkVolumeSeparation(root, []criHostPath{{configPath: "shell.environments.other.cri.volumes[0].hostPath.path", path: sibling}}))
}

func TestEmptyDirDiscoveryAnnotationAgreement(t *testing.T) {
	root := t.TempDir()
	require.NoError(t, os.Chmod(root, 0o700))
	cfg := criLifecycleTestEffective(t, func(c *config.ShellEffective) {
		c.CRI.EmptyDirRoot = root
		c.CRI.Volumes = []config.ShellVolume{{Name: "scratch", EmptyDir: &config.ShellEmptyDir{}}}
		c.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "scratch", MountPath: "/scratch"}}
	})
	const instance = "bot-123"
	const sandboxID = "sandbox-1"
	const containerID = "container-1"
	fingerprint := newEmptyDirLocation(root, cfg.CRI.RuntimeEndpoint, instance, cfg.Name).fingerprint()

	cases := []struct {
		name            string
		containerAnns   map[string]string
		statusAnns      map[string]string
		wantGeneration  string
		wantFingerprint string
	}{
		{
			name:            "container annotations are used when status has none",
			containerAnns:   map[string]string{emptyDirAnnotationKey: "work-1", emptyDirRootAnnotationKey: fingerprint},
			wantGeneration:  "work-1",
			wantFingerprint: fingerprint,
		},
		{
			name:            "status annotations are adopted when container has none",
			statusAnns:      map[string]string{emptyDirAnnotationKey: "work-2", emptyDirRootAnnotationKey: fingerprint},
			wantGeneration:  "work-2",
			wantFingerprint: fingerprint,
		},
		{
			name:            "mismatched root fingerprints cannot be attributed",
			containerAnns:   map[string]string{emptyDirAnnotationKey: "work-1", emptyDirRootAnnotationKey: fingerprint},
			statusAnns:      map[string]string{emptyDirAnnotationKey: "work-1", emptyDirRootAnnotationKey: "sha256:different"},
			wantGeneration:  "work-1",
			wantFingerprint: "",
		},
		{
			name:            "mismatched generations cannot be attributed",
			containerAnns:   map[string]string{emptyDirAnnotationKey: "work-1", emptyDirRootAnnotationKey: fingerprint},
			statusAnns:      map[string]string{emptyDirAnnotationKey: "work-2", emptyDirRootAnnotationKey: fingerprint},
			wantGeneration:  "work-1",
			wantFingerprint: "",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			client := &criLifecycleTestClient{}
			executor := criLifecycleTestNewExecutor(t, cfg, client, instance)
			container := criLifecycleTestExpectedContainer(containerID, instance)
			container.Annotations = tc.containerAnns
			client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
				return []*runtimeapi.PodSandbox{criLifecycleTestSandbox(sandboxID, instance)}, nil
			}
			client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
				return &runtimeapi.PodSandboxStatus{
					Id:          sandboxID,
					Metadata:    criLifecycleTestSandboxMetadata(instance),
					State:       runtimeapi.PodSandboxState_SANDBOX_READY,
					Annotations: map[string]string{sandboxSeccompKey: "RuntimeDefault"},
				}, nil
			}
			client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
				return []*runtimeapi.Container{container}, nil
			}
			client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
				status := criLifecycleTestContainerStatus(
					id,
					executor.model.ConfigHash(),
					runtimeapi.ContainerState_CONTAINER_RUNNING,
					testNow(),
				)
				if tc.statusAnns != nil {
					status.Annotations[emptyDirAnnotationKey] = tc.statusAnns[emptyDirAnnotationKey]
					status.Annotations[emptyDirRootAnnotationKey] = tc.statusAnns[emptyDirRootAnnotationKey]
				}
				return status, nil
			}
			discovery := executor.Discover(t.Context())
			require.Equal(t, criStatusRunning, discovery.Status, "%v", discovery.Err)
			assert.Equal(t, tc.wantGeneration, discovery.emptyDir.generation)
			assert.Equal(t, tc.wantFingerprint, discovery.emptyDir.fingerprint)
		})
	}
}

func TestEmptyDirRetireRequiresFingerprintAndValidGeneration(t *testing.T) {
	logs := criLifecycleTestCaptureLogs(t)
	root := t.TempDir()
	require.NoError(t, os.Chmod(root, 0o700))
	cfg := criLifecycleTestEffective(t, func(c *config.ShellEffective) {
		c.CRI.EmptyDirRoot = root
		c.CRI.Volumes = []config.ShellVolume{{Name: "scratch", EmptyDir: &config.ShellEmptyDir{}}}
		c.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "scratch", MountPath: "/scratch"}}
	})
	executor := criLifecycleTestNewExecutor(t, cfg, &criLifecycleTestClient{}, "bot-123")
	location := executor.emptyDirs()
	require.NoError(t, location.checkParent())
	parent := filepath.Join(location.root, location.parent)
	generation := filepath.Join(parent, "work-1")
	require.NoError(t, os.Mkdir(generation, 0o700))
	logger := executor.lifecycleLogger("recovery", "removed")
	require.NoError(t, location.retire(emptyDirEvidence{generation: "work-1", fingerprint: ""}, nil, logger))
	require.DirExists(t, generation)
	require.NoError(t, location.retire(emptyDirEvidence{generation: "work-1", fingerprint: "sha256:wrong"}, nil, logger))
	require.DirExists(t, generation)
	require.NoError(t, location.retire(emptyDirEvidence{generation: "../work-1", fingerprint: location.fingerprint()}, nil, logger))
	require.DirExists(t, generation)
	require.Contains(t, criPruneTestLogText(logs), "manual cleanup")
	require.NoError(t, location.retire(emptyDirEvidence{generation: "work-1", fingerprint: location.fingerprint()}, nil, logger))
	require.NoDirExists(t, generation)
}

func TestSandboxWithoutSeccompMarkerNeedsReplacement(t *testing.T) {
	const instance = "bot-123"
	client := &criLifecycleTestClient{}
	criLifecycleTestWireSingle(client, runtimeapi.PodSandboxState_SANDBOX_READY, nil)
	client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
		old := criLifecycleTestSandbox("sandbox-1", instance)
		old.Annotations = nil
		return []*runtimeapi.PodSandbox{old}, nil
	}
	client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
		return &runtimeapi.PodSandboxStatus{
			Id:       "sandbox-1",
			Metadata: criLifecycleTestSandboxMetadata(instance),
			State:    runtimeapi.PodSandboxState_SANDBOX_READY,
		}, nil
	}
	e := criLifecycleTestNewExecutor(t, criLifecycleTestEffective(t, nil), client, instance)
	require.Equal(t, criStatusUnready, e.Discover(t.Context()).Status)
}

func TestEmptyDirRechecksHostPathAfterImageLookup(t *testing.T) {
	root := t.TempDir()
	require.NoError(t, os.Chmod(root, 0o700))
	hostDir := filepath.Join(t.TempDir(), "host")
	require.NoError(t, os.Mkdir(hostDir, 0o755))
	cfg := criLifecycleTestEffective(t, func(e *config.ShellEffective) {
		e.CRI.EmptyDirRoot = root
		e.CRI.Volumes = []config.ShellVolume{
			{Name: "tmp", EmptyDir: &config.ShellEmptyDir{}},
			{Name: "host", HostPath: config.ShellHostPath{Type: "Directory", Path: hostDir}},
		}
		e.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "tmp", MountPath: "/work"}, {Name: "host", MountPath: "/data"}}
	})
	const instance = "bot-123"
	client := &criLifecycleTestClient{
		imageStatus: func(context.Context, string) (*runtimeapi.Image, error) {
			require.NoError(t, os.Remove(hostDir))
			require.NoError(t, os.Symlink(root, hostDir))
			return &runtimeapi.Image{}, nil
		},
	}
	criLifecycleTestWireSingle(client, runtimeapi.PodSandboxState_SANDBOX_READY, []*runtimeapi.Container{
		criLifecycleTestExpectedContainer("container-1", instance),
	})
	client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
		return &runtimeapi.ContainerStatus{Id: id, State: runtimeapi.ContainerState_CONTAINER_EXITED}, nil
	}
	executor := criLifecycleTestNewExecutor(t, cfg, client, instance)
	require.ErrorContains(t, executor.StartupEnsure(t.Context()), "must not overlap")
	require.Equal(t, []string{"ListPodSandboxes", "PodSandboxStatus", "ListContainers", "ContainerStatus", "ImageStatus"}, client.methodNames())
}

func TestEmptyDirSeparationRecheckRejectsOtherEnvironmentHostPath(t *testing.T) {
	root := t.TempDir()
	require.NoError(t, os.Chmod(root, 0o700))
	cfg := criLifecycleTestEffective(t, func(e *config.ShellEffective) {
		e.CRI.EmptyDirRoot = root
		e.CRI.Volumes = []config.ShellVolume{{Name: "tmp", EmptyDir: &config.ShellEmptyDir{}}}
		e.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "tmp", MountPath: "/work"}}
	})
	overlapping := config.ShellEffective{
		Name:    "other",
		Runtime: "cri",
		CRI: config.ShellCRIEffective{
			Volumes: []config.ShellVolume{{Name: "data", HostPath: config.ShellHostPath{Path: filepath.Join(root, "data"), Type: "DirectoryOrCreate"}}},
		},
	}
	client := &criLifecycleTestClient{}
	executor, err := newCRIExecutor(cfg, client, "bot-123", criHostPaths(map[string]config.ShellEffective{"cri": cfg, "other": overlapping}, cfg.CRI.RuntimeEndpoint))
	require.NoError(t, err)
	_, err = executor.createContainerInSandbox(t.Context(), "sandbox-1", &runtimeapi.PodSandboxConfig{})
	require.ErrorContains(t, err, "shell.environments.other.cri.volumes[0].hostPath.path")
	require.Empty(t, client.methodNames())
}

func testNow() time.Time {
	return time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
}

func TestCRIEmptyDirSeparationCoversEndpointAndSeccompProfiles(t *testing.T) {
	base := t.TempDir()
	root := filepath.Join(base, "empty")
	require.NoError(t, os.Mkdir(root, 0o700))
	alias := filepath.Join(t.TempDir(), "alias")
	require.NoError(t, os.Symlink(root, alias))
	endpoint := fmt.Sprintf("unix://%s", filepath.Join(root, "cri.sock"))
	environments := map[string]config.ShellEffective{
		"alpha": {
			Name:    "alpha",
			Runtime: "cri",
			CRI: config.ShellCRIEffective{
				RuntimeEndpoint: endpoint,
			},
		},
		"beta": {
			Name:    "beta",
			Runtime: "cri",
			CRI: config.ShellCRIEffective{
				RuntimeEndpoint: "unix:///run/cri-dockerd.sock",
				SeccompProfile: config.ShellSeccompProfile{
					Type:             "Localhost",
					LocalhostProfile: filepath.Join(alias, "profile.json"),
				},
			},
		},
	}
	paths := criHostPaths(environments, endpoint)
	require.Len(t, paths, 2)
	err := checkVolumeSeparation(root, paths)
	require.Error(t, err)
	for _, source := range paths {
		err := checkVolumeSeparation(root, []criHostPath{source})
		require.Error(t, err, "protected path %q must be rejected individually", source.configPath)
	}
	hostOnly := map[string]config.ShellEffective{
		"local": {Name: "local", Runtime: "host"},
	}
	endpointPaths := criHostPaths(hostOnly, endpoint)
	require.Len(t, endpointPaths, 1)
	assert.Equal(t, "shell.cri.runtimeEndpoint", endpointPaths[0].configPath)
	require.ErrorContains(t, checkVolumeSeparation(root, endpointPaths), "shell.cri.runtimeEndpoint")
}
