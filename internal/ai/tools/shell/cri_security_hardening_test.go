package shell

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/tools/filesystem"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zaptest/observer"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

var securityTestGenerationPattern = regexp.MustCompile(`^work-[0-9]+$`)

func securityTestModel(t *testing.T, effective config.ShellEffective) workloadModel {
	t.Helper()
	model, err := newWorkloadModel(effective)
	require.NoError(t, err)
	return model
}

func securityTestHostPathEffective(t *testing.T, hostPath, hostPathType string) config.ShellEffective {
	t.Helper()
	effective := workloadTestEffective(t, nil)
	effective.CRI.Volumes = []config.ShellVolume{{
		Name:     "data",
		HostPath: config.ShellHostPath{Path: hostPath, Type: hostPathType},
	}}
	effective.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "data", MountPath: "/data"}}
	effective.CRI.RuntimeEndpoint = "unix:///run/cri-dockerd.sock"
	return effective
}

func securityTestEmptyDirEffective(t *testing.T, root string, mounts ...config.ShellVolumeMount) config.ShellEffective {
	t.Helper()
	effective := workloadTestEffective(t, nil)
	effective.CRI.EmptyDirRoot = root
	effective.CRI.Volumes = []config.ShellVolume{{Name: "scratch", EmptyDir: &config.ShellEmptyDir{}}}
	effective.CRI.VolumeMounts = mounts
	return effective
}

func securityTestStartupWarnings(logs *observer.ObservedLogs) []observer.LoggedEntry {
	warnings := make([]observer.LoggedEntry, 0)
	for _, entry := range logs.All() {
		fields := entry.ContextMap()
		if fmt.Sprint(fields["component"]) == "shell" &&
			fmt.Sprint(fields["stage"]) == "startup" &&
			fmt.Sprint(fields["outcome"]) == "warning" {
			warnings = append(warnings, entry)
		}
	}
	return warnings
}

func TestWorkloadSeccompProfilesAndSandboxAnnotation(t *testing.T) {
	t.Run("default container and sandbox use RuntimeDefault", func(t *testing.T) {
		model := securityTestModel(t, workloadTestEffective(t, nil))
		assert.Equal(t, config.ShellSeccompProfile{Type: "RuntimeDefault"}, model.seccomp)

		container := model.NewContainerConfig("bot-123")
		require.NotNil(t, container.Linux)
		require.NotNil(t, container.Linux.SecurityContext)
		require.NotNil(t, container.Linux.SecurityContext.Seccomp)
		assert.Equal(t, runtimeapi.SecurityProfile_RuntimeDefault, container.Linux.SecurityContext.Seccomp.ProfileType)
		assert.Empty(t, container.Linux.SecurityContext.Seccomp.LocalhostRef)

		sandbox, err := model.NewSandboxConfig("bot-123")
		require.NoError(t, err)
		assert.Equal(t, "RuntimeDefault", sandbox.Annotations[sandboxSeccompKey])
		require.NotNil(t, sandbox.Linux)
		require.NotNil(t, sandbox.Linux.SecurityContext)
		require.NotNil(t, sandbox.Linux.SecurityContext.Seccomp)
		assert.Equal(t, runtimeapi.SecurityProfile_RuntimeDefault, sandbox.Linux.SecurityContext.Seccomp.ProfileType)
	})

	t.Run("Localhost maps the profile reference and sandbox stays RuntimeDefault", func(t *testing.T) {
		effective := workloadTestEffective(t, nil)
		effective.CRI.SeccompProfile = config.ShellSeccompProfile{
			Type:             "Localhost",
			LocalhostProfile: "/etc/seccomp/shell.json",
		}
		model := securityTestModel(t, effective)
		container := model.NewContainerConfig("bot-123")
		seccomp := container.Linux.SecurityContext.Seccomp
		require.NotNil(t, seccomp)
		assert.Equal(t, runtimeapi.SecurityProfile_Localhost, seccomp.ProfileType)
		assert.Equal(t, "/etc/seccomp/shell.json", seccomp.LocalhostRef)

		sandbox, err := model.NewSandboxConfig("bot-123")
		require.NoError(t, err)
		assert.Equal(t, runtimeapi.SecurityProfile_RuntimeDefault, sandbox.Linux.SecurityContext.Seccomp.ProfileType)
		assert.Empty(t, sandbox.Linux.SecurityContext.Seccomp.LocalhostRef)
		assert.Equal(t, "RuntimeDefault", sandbox.Annotations[sandboxSeccompKey])
	})

	t.Run("Unconfined maps the profile while sandbox stays RuntimeDefault", func(t *testing.T) {
		effective := workloadTestEffective(t, nil)
		effective.CRI.SeccompProfile = config.ShellSeccompProfile{Type: "Unconfined"}
		model := securityTestModel(t, effective)
		container := model.NewContainerConfig("bot-123")
		seccomp := container.Linux.SecurityContext.Seccomp
		require.NotNil(t, seccomp)
		assert.Equal(t, runtimeapi.SecurityProfile_Unconfined, seccomp.ProfileType)
		assert.Empty(t, seccomp.LocalhostRef)

		sandbox, err := model.NewSandboxConfig("bot-123")
		require.NoError(t, err)
		assert.Equal(t, runtimeapi.SecurityProfile_RuntimeDefault, sandbox.Linux.SecurityContext.Seccomp.ProfileType)
	})

	t.Run("invalid seccomp profiles are rejected", func(t *testing.T) {
		cases := []config.ShellSeccompProfile{
			{Type: "Bogus"},
			{Type: "Localhost"},
			{Type: "Localhost", LocalhostProfile: "relative/profile.json"},
			{Type: "Localhost", LocalhostProfile: "/etc/seccomp/../shell.json"},
			{Type: "Localhost", LocalhostProfile: "/etc/seccomp/shell.json/"},
			{Type: "Localhost", LocalhostProfile: "/etc/seccomp/\x00shell.json"},
			{Type: "RuntimeDefault", LocalhostProfile: "/etc/seccomp/shell.json"},
			{Type: "Unconfined", LocalhostProfile: "/etc/seccomp/shell.json"},
		}
		for _, profile := range cases {
			effective := workloadTestEffective(t, nil)
			effective.CRI.SeccompProfile = profile
			_, err := newWorkloadModel(effective)
			require.Error(t, err, "profile %+v", profile)
			assert.Contains(t, err.Error(), "shell.environments.cri.cri.securityContext.seccompProfile")
			assert.Contains(t, err.Error(), "retry")
		}
	})
}

func TestWorkloadConfigHashIncludesSecuritySettings(t *testing.T) {
	assert.Equal(t, 2, workloadConfigHashVersion)

	base := workloadTestEffective(t, nil)
	baseHash := workloadTestHash(t, base)

	localhostA := base
	localhostA.CRI.SeccompProfile = config.ShellSeccompProfile{Type: "Localhost", LocalhostProfile: "/etc/seccomp/a.json"}
	localhostB := base
	localhostB.CRI.SeccompProfile = config.ShellSeccompProfile{Type: "Localhost", LocalhostProfile: "/etc/seccomp/b.json"}
	unconfined := base
	unconfined.CRI.SeccompProfile = config.ShellSeccompProfile{Type: "Unconfined"}

	hashA := workloadTestHash(t, localhostA)
	hashB := workloadTestHash(t, localhostB)
	hashUnconfined := workloadTestHash(t, unconfined)
	assert.NotEqual(t, baseHash, hashA)
	assert.NotEqual(t, baseHash, hashUnconfined)
	assert.NotEqual(t, hashA, hashB)
	assert.NotEqual(t, hashA, hashUnconfined)

	rootA := t.TempDir()
	rootB := t.TempDir()
	mount := []config.ShellVolumeMount{{Name: "scratch", MountPath: "/scratch"}}
	effectiveA := securityTestEmptyDirEffective(t, rootA, mount...)
	effectiveB := securityTestEmptyDirEffective(t, rootB, mount...)
	hashRootA := workloadTestHash(t, effectiveA)
	hashRootB := workloadTestHash(t, effectiveB)
	assert.NotEqual(t, hashRootA, hashRootB)
}

func TestWorkloadImplicitEmptyDirTmpRules(t *testing.T) {
	t.Run("readOnlyRoot with emptyDirRoot adds implicit tmp emptyDir", func(t *testing.T) {
		root := t.TempDir()
		effective := workloadTestEffective(t, nil)
		effective.CRI.ReadOnlyRootFilesystem = true
		effective.CRI.EmptyDirRoot = root
		model := securityTestModel(t, effective)

		assert.Equal(t, root, model.emptyDirRoot)
		require.Len(t, model.mounts, 1)
		assert.Equal(t, workloadMount{
			VolumeName: implicitEmptyDirTmpVolumeName,
			MountPath:  implicitEmptyDirTmpMountPath,
		}, model.mounts[0])
		require.Len(t, model.volumes, 1)
		assert.Equal(t, "emptyDir", model.volumes[0].Type)
		assert.Equal(t, implicitEmptyDirTmpVolumeName, model.volumes[0].Name)
		assert.Empty(t, model.volumes[0].HostPath)

		container := model.NewContainerConfig("bot-123")
		require.Len(t, container.Mounts, 1)
		assert.Equal(t, implicitEmptyDirTmpMountPath, container.Mounts[0].ContainerPath)
		assert.Empty(t, container.Mounts[0].HostPath)
	})

	t.Run("readOnlyRoot without emptyDirRoot has no implicit tmp mount", func(t *testing.T) {
		effective := workloadTestEffective(t, nil)
		effective.CRI.ReadOnlyRootFilesystem = true
		model := securityTestModel(t, effective)
		assert.False(t, model.usesEmptyDir)
		assert.Empty(t, model.mounts)
		assert.Empty(t, model.volumes)
	})

	t.Run("writable root with emptyDirRoot does not add implicit tmp mount", func(t *testing.T) {
		root := t.TempDir()
		effective := workloadTestEffective(t, nil)
		effective.CRI.EmptyDirRoot = root
		model := securityTestModel(t, effective)
		assert.False(t, model.usesEmptyDir)
		assert.Empty(t, model.mounts)
		assert.Empty(t, model.volumes)
	})

	t.Run("explicit tmp mount suppresses the implicit tmp mount", func(t *testing.T) {
		root := t.TempDir()
		effective := workloadTestEffective(t, nil)
		effective.CRI.ReadOnlyRootFilesystem = true
		effective.CRI.EmptyDirRoot = root
		effective.CRI.Volumes = []config.ShellVolume{{
			Name:     "data",
			HostPath: config.ShellHostPath{Path: filepath.Join(root, "data"), Type: "DirectoryOrCreate"},
		}}
		effective.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "data", MountPath: "/tmp/"}}
		model := securityTestModel(t, effective)

		assert.False(t, model.usesEmptyDir)
		require.Len(t, model.mounts, 1)
		assert.Equal(t, "/tmp/", model.mounts[0].MountPath)
		assert.Equal(t, "data", model.mounts[0].VolumeName)
	})

	t.Run("emptyDir volume with relative root is rejected by the model", func(t *testing.T) {
		effective := securityTestEmptyDirEffective(t, "relative/root", config.ShellVolumeMount{Name: "scratch", MountPath: "/scratch"})
		_, err := newWorkloadModel(effective)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.cri.emptyDirRoot must be an absolute path")
	})

	t.Run("reserved implicit tmp volume name is rejected", func(t *testing.T) {
		root := t.TempDir()
		effective := workloadTestEffective(t, nil)
		effective.CRI.EmptyDirRoot = root
		effective.CRI.ReadOnlyRootFilesystem = true
		effective.CRI.Volumes = []config.ShellVolume{{
			Name:     implicitEmptyDirTmpVolumeName,
			EmptyDir: &config.ShellEmptyDir{},
		}}
		effective.CRI.VolumeMounts = []config.ShellVolumeMount{{
			Name:      implicitEmptyDirTmpVolumeName,
			MountPath: "/data",
		}}
		_, err := newWorkloadModel(effective)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.environments.cri.cri.volumes[0].name")
		assert.Contains(t, err.Error(), implicitEmptyDirTmpVolumeName)
		assert.Contains(t, err.Error(), "reserved")
	})
}

func TestWorkloadHostPathProvisioningHardening(t *testing.T) {
	t.Run("root hostPath is rejected", func(t *testing.T) {
		model := securityTestModel(t, securityTestHostPathEffective(t, "/", "Directory"))
		err := model.ProvisionVolumes()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "must not be")
		assert.Contains(t, err.Error(), `"/"`)
	})

	t.Run("symlink hostPath is rejected", func(t *testing.T) {
		target := t.TempDir()
		link := filepath.Join(t.TempDir(), "link")
		require.NoError(t, os.Symlink(target, link))
		model := securityTestModel(t, securityTestHostPathEffective(t, link, "Directory"))
		err := model.ProvisionVolumes()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "symlink")
	})

	t.Run("symlinked ancestor path is rejected", func(t *testing.T) {
		base := t.TempDir()
		target := filepath.Join(base, "target")
		require.NoError(t, os.Mkdir(target, 0o755))
		link := filepath.Join(base, "link")
		require.NoError(t, os.Symlink(target, link))
		model := securityTestModel(t, securityTestHostPathEffective(t, filepath.Join(link, "child"), "DirectoryOrCreate"))
		err := model.ProvisionVolumes()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "symlink")
		_, statErr := os.Lstat(filepath.Join(target, "child"))
		assert.Error(t, statErr, "rejected path must not be created")
	})

	t.Run("non-directory hostPath is rejected", func(t *testing.T) {
		file := filepath.Join(t.TempDir(), "file")
		require.NoError(t, os.WriteFile(file, []byte("x"), 0o600))
		model := securityTestModel(t, securityTestHostPathEffective(t, file, "DirectoryOrCreate"))
		err := model.ProvisionVolumes()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "not a directory")
	})

	t.Run("missing Directory hostPath is rejected", func(t *testing.T) {
		missing := filepath.Join(t.TempDir(), "missing")
		model := securityTestModel(t, securityTestHostPathEffective(t, missing, "Directory"))
		err := model.ProvisionVolumes()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "does not exist")
	})

	t.Run("hostPath overlapping the CRI runtime endpoint is rejected", func(t *testing.T) {
		base := t.TempDir()
		effective := securityTestHostPathEffective(t, base, "Directory")
		effective.CRI.RuntimeEndpoint = fmt.Sprintf("unix://%s", filepath.Join(base, "cri.sock"))
		model := securityTestModel(t, effective)
		err := model.ProvisionVolumes()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "overlaps the CRI runtime endpoint")
	})

	t.Run("hostPath sibling of the CRI runtime endpoint is allowed", func(t *testing.T) {
		base := t.TempDir()
		host := filepath.Join(base, "cri.sock2")
		effective := securityTestHostPathEffective(t, host, "DirectoryOrCreate")
		effective.CRI.RuntimeEndpoint = fmt.Sprintf("unix://%s", filepath.Join(base, "cri.sock"))
		model := securityTestModel(t, effective)
		require.NoError(t, model.ProvisionVolumes())
		info, err := os.Stat(host)
		require.NoError(t, err)
		assert.True(t, info.IsDir())
	})

	t.Run("hostPath overlapping emptyDirRoot is rejected", func(t *testing.T) {
		root := filepath.Join(t.TempDir(), "empty-root")
		require.NoError(t, os.Mkdir(root, 0o700))
		effective := workloadTestEffective(t, nil)
		effective.CRI.EmptyDirRoot = root
		effective.CRI.Volumes = []config.ShellVolume{
			{Name: "scratch", EmptyDir: &config.ShellEmptyDir{}},
			{Name: "data", HostPath: config.ShellHostPath{Path: root, Type: "Directory"}},
		}
		effective.CRI.VolumeMounts = []config.ShellVolumeMount{
			{Name: "scratch", MountPath: "/scratch"},
			{Name: "data", MountPath: "/data"},
		}
		model := securityTestModel(t, effective)
		err := model.ProvisionVolumes()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "overlaps shell.cri.emptyDirRoot")
	})

	t.Run("non-clean hostPath is rejected by the model", func(t *testing.T) {
		effective := securityTestHostPathEffective(t, "/host/data/../data", "Directory")
		_, err := newWorkloadModel(effective)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "clean absolute path")
	})

	t.Run("hostPathsOverlap respects path boundaries", func(t *testing.T) {
		assert.True(t, hostPathsOverlap("/run", "/run/cri.sock"))
		assert.True(t, hostPathsOverlap("/run/cri.sock", "/run/cri.sock"))
		assert.True(t, hostPathsOverlap("/", "/run/cri.sock"))
		assert.False(t, hostPathsOverlap("/run/cri.sock2", "/run/cri.sock"))
		assert.False(t, hostPathsOverlap("/run/other", "/run/cri.sock"))
	})
}

func TestCRICrossEnvironmentSeccompMountIsolation(t *testing.T) {
	host := t.TempDir()
	mountedProfile := filepath.Join(host, "profile.json")
	require.NoError(t, os.WriteFile(mountedProfile, []byte("{}"), 0o600))
	newExecutor := func(t *testing.T, profile string, readOnly bool) (*criExecutor, *criLifecycleTestClient) {
		t.Helper()
		storage := securityTestHostPathEffective(t, host, "Directory")
		storage.CRI.InstanceName = "bot-123"
		storage.CRI.VolumeMounts[0].ReadOnly = readOnly
		protected := workloadTestEffective(t, nil)
		protected.Name = "protected"
		protected.CRI.SeccompProfile = config.ShellSeccompProfile{Type: "Localhost", LocalhostProfile: profile}
		snapshot := shellTestSnapshot(storage)
		snapshot.Environments[protected.Name] = protected
		client := &criLifecycleTestClient{}
		service, err := newService(snapshot, client)
		require.NoError(t, err)
		t.Cleanup(func() { require.NoError(t, service.Close()) })
		executor := service.runtimes[storage.Name].(*criExecutor)
		assert.Equal(t, securityTestModel(t, storage).ConfigHash(), executor.model.ConfigHash())
		return executor, client
	}

	const profileKey = "shell.environments.protected.cri.securityContext.seccompProfile.localhostProfile"
	t.Run("writable overlap blocks provisioning", func(t *testing.T) {
		executor, client := newExecutor(t, mountedProfile, false)
		require.ErrorContains(t, executor.prepareWorkload(t.Context()), profileKey)
		assert.Empty(t, client.methodNames())
	})

	t.Run("read-only overlap can be provisioned", func(t *testing.T) {
		executor, _ := newExecutor(t, mountedProfile, true)
		require.NoError(t, executor.model.ProvisionVolumes())
	})

	t.Run("retargeted profile blocks creation and verified reuse", func(t *testing.T) {
		profile := filepath.Join(t.TempDir(), "profile.json")
		require.NoError(t, os.WriteFile(profile, []byte("{}"), 0o600))
		executor, client := newExecutor(t, profile, false)
		require.NoError(t, executor.model.ProvisionVolumes())
		require.NoError(t, os.Remove(profile))
		require.NoError(t, os.Symlink(mountedProfile, profile))

		_, err := executor.createContainerInSandbox(t.Context(), "sandbox-1", &runtimeapi.PodSandboxConfig{})
		assert.ErrorContains(t, err, profileKey)
		assert.Empty(t, client.methodNames())

		criLifecycleTestWireRunning(client, executor, "bot-123", time.Now().Add(-time.Minute))
		executor.markVerified("container-1")
		id, _, err := executor.ensureLocked(t.Context())
		assert.ErrorContains(t, err, profileKey)
		assert.Empty(t, id)
	})
}

func TestCRIMountIsolation(t *testing.T) {
	host := t.TempDir()
	alias := filepath.Join(t.TempDir(), "alias")
	require.NoError(t, os.Symlink(host, alias))

	t.Run("socket alias on creation and verified reuse", func(t *testing.T) {
		cfg := securityTestHostPathEffective(t, host, "Directory")
		cfg.CRI.VolumeMounts[0].ReadOnly = true
		cfg.CRI.RuntimeEndpoint = fmt.Sprintf("unix://%s/cri.sock", alias)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, cfg, client, "bot-123")
		assert.ErrorContains(t, executor.model.ProvisionVolumes(), "overlaps the CRI runtime endpoint")
		criLifecycleTestWireRunning(client, executor, "bot-123", time.Now().Add(-time.Minute))
		executor.markVerified("container-1")
		id, _, err := executor.ensureLocked(t.Context())
		assert.ErrorContains(t, err, "overlaps the CRI runtime endpoint")
		assert.Empty(t, id)
	})

	t.Run("only read-only mounts may contain the profile", func(t *testing.T) {
		cfg := securityTestHostPathEffective(t, host, "Directory")
		require.NoError(t, os.WriteFile(filepath.Join(host, "profile.json"), []byte("{}"), 0o600))
		for _, dir := range []string{host, alias} {
			cfg.CRI.SeccompProfile = config.ShellSeccompProfile{Type: "Localhost", LocalhostProfile: filepath.Join(dir, "profile.json")}
			cfg.CRI.VolumeMounts[0].ReadOnly = false
			assert.ErrorContains(t, securityTestModel(t, cfg).ProvisionVolumes(), "localhostProfile")
			cfg.CRI.VolumeMounts[0].ReadOnly = true
			require.NoError(t, securityTestModel(t, cfg).ProvisionVolumes())
		}
	})

	t.Run("inactive emptyDirRoot remains private", func(t *testing.T) {
		cfg := securityTestHostPathEffective(t, host, "Directory")
		cfg.CRI.EmptyDirRoot = filepath.Join(host, "retained")
		require.NoError(t, os.Mkdir(cfg.CRI.EmptyDirRoot, 0o700))
		require.ErrorContains(t, securityTestModel(t, cfg).ProvisionVolumes(), "overlaps shell.cri.emptyDirRoot")
	})

	t.Run("intermediate links cannot be controlled by a writable mount", func(t *testing.T) {
		target := filepath.Join(t.TempDir(), "target")
		require.NoError(t, os.WriteFile(target, nil, 0o600))
		require.NoError(t, os.Symlink(target, filepath.Join(host, "link")))
		cfg := securityTestHostPathEffective(t, host, "Directory")
		cfg.CRI.SeccompProfile = config.ShellSeccompProfile{Type: "Localhost", LocalhostProfile: filepath.Join(alias, "link")}
		assert.ErrorContains(t, securityTestModel(t, cfg).ProvisionVolumes(), "localhostProfile")
		cfg.CRI.SeccompProfile = config.ShellSeccompProfile{}
		cfg.CRI.RuntimeEndpoint = fmt.Sprintf("unix://%s/link", alias)
		assert.ErrorContains(t, securityTestModel(t, cfg).ProvisionVolumes(), "overlaps the CRI runtime endpoint")
	})

	t.Run("profile link traverses a writable directory before dot dot", func(t *testing.T) {
		require.NoError(t, os.Mkdir(filepath.Join(host, "pivot"), 0o700))
		link := filepath.Join(t.TempDir(), "profile")
		require.NoError(t, os.Symlink(fmt.Sprintf("%s/pivot/../../profile.json", host), link))
		cfg := securityTestHostPathEffective(t, host, "Directory")
		cfg.CRI.SeccompProfile = config.ShellSeccompProfile{Type: "Localhost", LocalhostProfile: link}
		require.ErrorContains(t, securityTestModel(t, cfg).ProvisionVolumes(), "localhostProfile")
	})

	t.Run("mount changed after provisioning", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "data")
		cfg := securityTestHostPathEffective(t, dir, "DirectoryOrCreate")
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, cfg, client, "bot-123")
		require.NoError(t, executor.model.ProvisionVolumes())
		require.NoError(t, os.Remove(dir))
		_, err := executor.createContainerInSandbox(t.Context(), "sandbox-1", &runtimeapi.PodSandboxConfig{})
		assert.ErrorIs(t, err, os.ErrNotExist)
		require.NoError(t, os.WriteFile(dir, nil, 0o600))
		_, err = executor.createContainerInSandbox(t.Context(), "sandbox-1", &runtimeapi.PodSandboxConfig{})
		assert.ErrorContains(t, err, "not a directory")
		require.NoError(t, os.Remove(dir))
		require.NoError(t, os.Symlink(host, dir))
		_, err = executor.createContainerInSandbox(t.Context(), "sandbox-1", &runtimeapi.PodSandboxConfig{})
		assert.ErrorContains(t, err, "symlink")
		assert.Empty(t, client.methodNames())
	})

	t.Run("changed emptyDir parent blocks allocation and retirement", func(t *testing.T) {
		root := t.TempDir()
		require.NoError(t, os.Chmod(root, 0o700))
		cfg := securityTestEmptyDirEffective(t, root, config.ShellVolumeMount{Name: "scratch", MountPath: "/scratch"})
		executor := criLifecycleTestNewExecutor(t, cfg, &criLifecycleTestClient{}, "bot-123")
		require.NoError(t, executor.checkEmptyDirRoot())
		parent := executor.emptyDirParent()
		require.NoError(t, os.Remove(parent))
		other := t.TempDir()
		require.NoError(t, os.Mkdir(filepath.Join(other, "work-123"), 0o700))
		require.NoError(t, os.Symlink(other, parent))
		assert.Error(t, executor.mountEmptyDirs(executor.model.NewContainerConfig("bot-123")))
		require.NoError(t, executor.emptyDirs().retire(
			emptyDirEvidence{generation: "work-123", fingerprint: executor.emptyDirs().fingerprint()},
			executor.hostPaths,
			executor.lifecycleLogger("recovery", "removed"),
		))
		assert.DirExists(t, filepath.Join(other, "work-123"))
	})
}

func TestEmptyDirCheckAndMountLifecycle(t *testing.T) {
	root := filepath.Join(t.TempDir(), "empty-root")
	require.NoError(t, os.Mkdir(root, 0o700))
	effective := securityTestEmptyDirEffective(
		t,
		root,
		config.ShellVolumeMount{Name: "scratch", MountPath: "/scratch"},
		config.ShellVolumeMount{Name: "scratch", MountPath: "/scratch2"},
	)
	effective.CRI.ReadOnlyRootFilesystem = true
	client := &criLifecycleTestClient{}
	executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")

	require.NoError(t, executor.checkEmptyDirRoot())
	parent := executor.emptyDirParent()
	assert.Equal(t, root, filepath.Dir(parent))
	assert.True(t, strings.HasPrefix(filepath.Base(parent), "tg-harness-"))
	parentInfo, err := os.Lstat(parent)
	require.NoError(t, err)
	assert.True(t, parentInfo.IsDir())
	assert.Equal(t, os.FileMode(0o700), parentInfo.Mode().Perm())

	cfg := executor.model.NewContainerConfig("bot-123")
	require.Len(t, cfg.Mounts, 3)
	for _, mount := range cfg.Mounts {
		assert.Empty(t, mount.HostPath)
	}
	originalHash := cfg.Annotations[configHashAnnotationKey]

	require.NoError(t, executor.mountEmptyDirs(cfg))
	generation := cfg.Annotations[emptyDirAnnotationKey]
	require.Regexp(t, securityTestGenerationPattern, generation)
	assert.Equal(t, originalHash, cfg.Annotations[configHashAnnotationKey])

	generationDir := filepath.Join(parent, generation)
	generationInfo, err := os.Lstat(generationDir)
	require.NoError(t, err)
	assert.True(t, generationInfo.IsDir())
	assert.Equal(t, os.FileMode(0o700), generationInfo.Mode().Perm())

	leafByPath := make(map[string]string, len(cfg.Mounts))
	for _, mount := range cfg.Mounts {
		require.NotEmpty(t, mount.HostPath)
		leafDir := filepath.Dir(mount.HostPath)
		assert.Equal(t, generationDir, leafDir)
		info, statErr := os.Lstat(mount.HostPath)
		require.NoError(t, statErr)
		assert.True(t, info.IsDir())
		assert.Equal(t, os.FileMode(0o777), info.Mode().Perm())
		leafByPath[mount.ContainerPath] = mount.HostPath
	}
	assert.Equal(t, leafByPath["/scratch"], leafByPath["/scratch2"], "mounts of one emptyDir volume share a leaf")
	assert.NotEqual(t, leafByPath["/scratch"], leafByPath["/tmp"], "implicit tmp volume has its own leaf")

	assert.Equal(t, executor.emptyDirs().fingerprint(), cfg.Annotations[emptyDirRootAnnotationKey])
	for _, invalid := range []string{"", "work-x", fmt.Sprintf("../%s", generation), fmt.Sprintf("%s/child", generation)} {
		require.NoError(t, executor.emptyDirs().retire(
			emptyDirEvidence{generation: invalid, fingerprint: executor.emptyDirs().fingerprint()},
			executor.hostPaths,
			executor.lifecycleLogger("recovery", "removed"),
		))
		_, statErr := os.Lstat(generationDir)
		assert.NoError(t, statErr, "invalid generation %q must not remove anything", invalid)
	}
	require.NoError(t, executor.emptyDirs().retire(
		emptyDirEvidence{generation: generation, fingerprint: executor.emptyDirs().fingerprint()},
		executor.hostPaths,
		executor.lifecycleLogger("recovery", "removed"),
	))
	_, err = os.Lstat(generationDir)
	assert.ErrorIs(t, err, os.ErrNotExist)
	_, err = os.Lstat(parent)
	assert.NoError(t, err, "managed parent must survive generation retirement")

	t.Run("startup creates private root and missing parents", func(t *testing.T) {
		missing := filepath.Join(t.TempDir(), "new", "storage")
		e := securityTestEmptyDirEffective(t, missing, config.ShellVolumeMount{Name: "scratch", MountPath: "/scratch"})
		e.CRI.InstanceName = "workspace"
		service, err := newService(shellTestSnapshot(e), &criLifecycleTestClient{})
		require.NoError(t, err)
		t.Cleanup(func() { require.NoError(t, service.Close()) })
		require.NoDirExists(t, missing)
		require.NoError(t, service.Startup(t.Context()))
		for _, path := range []string{filepath.Dir(missing), missing} {
			info, err := os.Lstat(path)
			require.NoError(t, err)
			require.True(t, info.IsDir())
			require.Equal(t, os.FileMode(0o700), info.Mode().Perm())
		}
	})

	t.Run("parent only needs write and search permission", func(t *testing.T) {
		base := t.TempDir()
		require.NoError(t, os.Chmod(base, 0o300))
		t.Cleanup(func() { require.NoError(t, os.Chmod(base, 0o700)) })
		location := newEmptyDirLocation(filepath.Join(base, "storage"), "unix:///runtime", "workspace", "dev")
		require.NoError(t, location.checkParent())
		require.NoError(t, os.Chmod(base, 0o100))
		require.NoError(t, location.checkParent())
		if os.Geteuid() != 0 {
			blocked := newEmptyDirLocation(filepath.Join(base, "blocked"), "unix:///runtime", "workspace", "dev")
			require.ErrorIs(t, blocked.checkParent(), os.ErrPermission)
			require.NoDirExists(t, blocked.root)
		}
	})

	t.Run("missing root below symlink is never created", func(t *testing.T) {
		target := t.TempDir()
		link := filepath.Join(t.TempDir(), "link")
		require.NoError(t, os.Symlink(target, link))
		location := newEmptyDirLocation(filepath.Join(link, "storage"), "unix:///runtime", "workspace", "dev")
		require.ErrorContains(t, location.checkParent(), "without symlinks")
		require.NoDirExists(t, filepath.Join(target, "storage"))
	})

	t.Run("root with wrong mode is rejected", func(t *testing.T) {
		wrong := filepath.Join(t.TempDir(), "wrong-mode")
		require.NoError(t, os.Mkdir(wrong, 0o755))
		e := securityTestEmptyDirEffective(t, wrong, config.ShellVolumeMount{Name: "scratch", MountPath: "/scratch"})
		x := criLifecycleTestNewExecutor(t, e, &criLifecycleTestClient{}, "bot-123")
		err := x.checkEmptyDirRoot()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "0700")
	})

	t.Run("symlink root is rejected", func(t *testing.T) {
		realRoot := filepath.Join(t.TempDir(), "real")
		require.NoError(t, os.Mkdir(realRoot, 0o700))
		linkRoot := filepath.Join(t.TempDir(), "link")
		require.NoError(t, os.Symlink(realRoot, linkRoot))
		e := securityTestEmptyDirEffective(t, linkRoot, config.ShellVolumeMount{Name: "scratch", MountPath: "/scratch"})
		x := criLifecycleTestNewExecutor(t, e, &criLifecycleTestClient{}, "bot-123")
		err := x.checkEmptyDirRoot()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "without symlinks")
	})

	t.Run("hostPath inside emptyDirRoot is rejected", func(t *testing.T) {
		realRoot := filepath.Join(t.TempDir(), "root")
		require.NoError(t, os.Mkdir(realRoot, 0o700))
		e := securityTestEmptyDirEffective(t, realRoot, config.ShellVolumeMount{Name: "scratch", MountPath: "/scratch"})
		e.CRI.Volumes = append(e.CRI.Volumes, config.ShellVolume{
			Name:     "data",
			HostPath: config.ShellHostPath{Path: filepath.Join(realRoot, "data"), Type: "DirectoryOrCreate"},
		})
		e.CRI.VolumeMounts = append(e.CRI.VolumeMounts, config.ShellVolumeMount{Name: "data", MountPath: "/data"})
		x := criLifecycleTestNewExecutor(t, e, &criLifecycleTestClient{}, "bot-123")
		err := x.prepareWorkload(t.Context())
		require.ErrorContains(t, err, "overlaps shell.cri.emptyDirRoot")
		assert.NoDirExists(t, x.emptyDirParent())
	})
}

func TestEmptyDirLifecycleRetiresGenerationOnlyAfterConfirmedRemoval(t *testing.T) {
	const instanceName = "bot-123"
	const oldGeneration = "work-123"
	now := time.Date(2026, 12, 28, 12, 0, 0, 0, time.UTC)

	setup := func(t *testing.T, removeErr error) (*criLifecycleTestClient, *criExecutor, *criLifecycleTestStreamRecorder, string, string) {
		t.Helper()
		root := filepath.Join(t.TempDir(), "empty-root")
		require.NoError(t, os.Mkdir(root, 0o700))
		effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.EmptyDirRoot = root
			effective.CRI.Volumes = []config.ShellVolume{{Name: "scratch", EmptyDir: &config.ShellEmptyDir{}}}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "scratch", MountPath: "/scratch"}}
		})
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceName)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)

		oldGenerationDir := filepath.Join(executor.emptyDirParent(), oldGeneration)
		require.NoError(t, os.MkdirAll(oldGenerationDir, 0o700))

		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", instanceName)}, nil
		}
		client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
			return &runtimeapi.PodSandboxStatus{
				Id:          "sandbox-1",
				Metadata:    criLifecycleTestSandboxMetadata(instanceName),
				State:       runtimeapi.PodSandboxState_SANDBOX_READY,
				Annotations: map[string]string{sandboxSeccompKey: "RuntimeDefault"},
			}, nil
		}
		client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
			return []*runtimeapi.Container{criLifecycleTestExpectedContainer("container-1", instanceName)}, nil
		}
		client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
			return &runtimeapi.ContainerStatus{
				Id:        id,
				State:     runtimeapi.ContainerState_CONTAINER_EXITED,
				StartedAt: now.UnixNano(),
				Annotations: map[string]string{
					configHashAnnotationKey:   executor.model.ConfigHash(),
					emptyDirAnnotationKey:     oldGeneration,
					emptyDirRootAnnotationKey: executor.emptyDirs().fingerprint(),
				},
			}, nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		if removeErr != nil {
			client.removeContainer = func(context.Context, string) error {
				return removeErr
			}
		}
		return client, executor, recorder, root, oldGenerationDir
	}

	t.Run("generation is replaced after RemoveContainer succeeds", func(t *testing.T) {
		client, executor, _, _, oldGenerationDir := setup(t, nil)
		var createdConfig *runtimeapi.ContainerConfig
		client.createContainer = func(
			_ context.Context,
			_ string,
			cfg *runtimeapi.ContainerConfig,
			_ *runtimeapi.PodSandboxConfig,
		) (string, error) {
			createdConfig = cfg
			return "container-new", nil
		}

		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Equal(t, 1, client.callCount("RemoveContainer"))
		assert.Equal(t, 1, client.callCount("CreateContainer"))
		_, err := os.Lstat(oldGenerationDir)
		assert.ErrorIs(t, err, os.ErrNotExist)

		require.NotNil(t, createdConfig)
		newGeneration := createdConfig.Annotations[emptyDirAnnotationKey]
		require.Regexp(t, securityTestGenerationPattern, newGeneration)
		assert.NotEqual(t, oldGeneration, newGeneration)
		require.Len(t, createdConfig.Mounts, 1)
		assert.Equal(t, filepath.Join(executor.emptyDirParent(), newGeneration), filepath.Dir(createdConfig.Mounts[0].HostPath))
		info, statErr := os.Lstat(createdConfig.Mounts[0].HostPath)
		require.NoError(t, statErr)
		assert.Equal(t, os.FileMode(0o777), info.Mode().Perm())
	})

	t.Run("failed removal keeps the generation and creates nothing", func(t *testing.T) {
		removeErr := errors.New("remove failed")
		client, executor, _, _, oldGenerationDir := setup(t, removeErr)
		createCalls := 0
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			createCalls++
			return "container-new", nil
		}

		err := executor.StartupEnsure(t.Context())
		require.Error(t, err)
		assert.ErrorIs(t, err, removeErr)
		assert.Equal(t, 1, client.callCount("RemoveContainer"))
		assert.Zero(t, createCalls)
		assert.Zero(t, client.callCount("StartContainer"))
		_, statErr := os.Lstat(oldGenerationDir)
		assert.NoError(t, statErr, "failed removal must keep the recorded generation")
		entries, readErr := os.ReadDir(executor.emptyDirParent())
		require.NoError(t, readErr)
		require.Len(t, entries, 1)
		assert.Equal(t, oldGeneration, entries[0].Name())
	})
}

func TestLegacySandboxWithoutSeccompAnnotationIsUnready(t *testing.T) {
	const instanceName = "bot-123"

	wireLegacySandbox := func(client *criLifecycleTestClient, containers []*runtimeapi.Container) {
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			sandbox := criLifecycleTestSandbox("sandbox-1", instanceName)
			sandbox.Annotations = nil
			return []*runtimeapi.PodSandbox{sandbox}, nil
		}
		client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
			return &runtimeapi.PodSandboxStatus{
				Id:       "sandbox-1",
				Metadata: criLifecycleTestSandboxMetadata(instanceName),
				State:    runtimeapi.PodSandboxState_SANDBOX_READY,
			}, nil
		}
		client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
			return containers, nil
		}
	}

	t.Run("discovery reports an unready sandbox with no container", func(t *testing.T) {
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, criLifecycleTestEffective(t, nil), client, instanceName)
		wireLegacySandbox(client, nil)
		discovery := executor.Discover(t.Context())
		assert.Equal(t, criStatusUnready, discovery.Status)
		assert.Equal(t, "sandbox-1", discovery.SandboxID)
		assert.True(t, discovery.RecreationPending)
		assert.NotContains(t, discovery.Details, "ready but")
	})

	t.Run("discovery reports an unready sandbox that still has a container", func(t *testing.T) {
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, criLifecycleTestEffective(t, nil), client, instanceName)
		wireLegacySandbox(client, []*runtimeapi.Container{criLifecycleTestExpectedContainer("container-1", instanceName)})
		discovery := executor.Discover(t.Context())
		assert.Equal(t, criStatusUnready, discovery.Status)
		assert.Equal(t, "container-1", discovery.ContainerID)
		assert.Equal(t, "sandbox-1", discovery.SandboxID)
	})

	t.Run("legacy sandbox is replaced with a RuntimeDefault sandbox", func(t *testing.T) {
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, criLifecycleTestEffective(t, nil), client, instanceName)
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		wireLegacySandbox(client, nil)
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		var runConfig *runtimeapi.PodSandboxConfig
		client.runPodSandbox = func(_ context.Context, cfg *runtimeapi.PodSandboxConfig) (string, error) {
			runConfig = cfg
			return "sandbox-new", nil
		}
		createdInSandbox := ""
		client.createContainer = func(
			_ context.Context,
			sandboxID string,
			_ *runtimeapi.ContainerConfig,
			_ *runtimeapi.PodSandboxConfig,
		) (string, error) {
			createdInSandbox = sandboxID
			return "container-new", nil
		}

		require.NoError(t, executor.StartupEnsure(t.Context()))
		assert.Equal(t, 1, client.callCount("RemovePodSandbox"))
		removes := client.callsByName("RemovePodSandbox")
		require.Len(t, removes, 1)
		assert.Equal(t, "sandbox-1", removes[0].SandboxID)
		assert.Equal(t, 1, client.callCount("RunPodSandbox"))
		require.NotNil(t, runConfig)
		assert.Equal(t, "RuntimeDefault", runConfig.Annotations[sandboxSeccompKey])
		require.NotNil(t, runConfig.Linux)
		require.NotNil(t, runConfig.Linux.SecurityContext)
		require.NotNil(t, runConfig.Linux.SecurityContext.Seccomp)
		assert.Equal(t, runtimeapi.SecurityProfile_RuntimeDefault, runConfig.Linux.SecurityContext.Seccomp.ProfileType)
		assert.Equal(t, "sandbox-new", createdInSandbox)
	})
}

func TestCRIErrorRedactorIncludesEmptyDirRootAndSeccompProfile(t *testing.T) {
	root := "/etc/tg-secret-empty-root"
	profile := "/etc/tg-secret-seccomp/profile.json"
	effective := workloadTestEffective(t, nil)
	effective.CRI.EmptyDirRoot = root
	effective.CRI.SeccompProfile = config.ShellSeccompProfile{Type: "Localhost", LocalhostProfile: profile}
	redactor := newCRIErrorRedactor(effective, "bot-secret")

	text := fmt.Sprintf(
		"emptyDirRoot %s generation %s profile %s keep=yes",
		root,
		filepath.Join(root, "tg-harness-abc", "work-1"),
		profile,
	)
	redacted := redactor.Redact(text)
	assert.NotContains(t, redacted, root)
	assert.NotContains(t, redacted, profile)
	assert.Contains(t, redacted, "[redacted]")
	assert.Contains(t, redacted, "keep=yes")
}

func TestShellServiceStartupSecurityWarnings(t *testing.T) {
	t.Run("warns once for implicit root identity and Unconfined even when startup fails", func(t *testing.T) {
		logs := criLifecycleTestCaptureLogs(t)
		effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.InstanceName = "instance"
			effective.CRI.RunAsUser = nil
			effective.CRI.SeccompProfile = config.ShellSeccompProfile{Type: "Unconfined"}
		})
		startupErr := errors.New("CRI start stage failed: sentinel")
		client := &criLifecycleTestClient{
			listPodSandboxes: func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
				return nil, startupErr
			},
		}
		service, err := newService(shellTestSnapshot(effective), client)
		require.NoError(t, err)

		require.ErrorIs(t, service.Startup(t.Context()), startupErr)
		require.ErrorIs(t, service.Startup(t.Context()), startupErr)
		assert.Equal(t, 1, client.callCount("ListPodSandboxes"))

		warnings := securityTestStartupWarnings(logs)
		require.Len(t, warnings, 2)
		joined := fmt.Sprintf("%s %s", criLifecycleTestLogText(warnings[0]), criLifecycleTestLogText(warnings[1]))
		assert.Contains(t, joined, "runAsUser")
		assert.Contains(t, joined, "shell.environments.cri.cri.securityContext.runAsUser")
		assert.Contains(t, joined, "image identity (often root/0)")
		assert.Contains(t, joined, "Unconfined")
	})

	t.Run("warning matrix for explicit identity and seccomp types", func(t *testing.T) {
		cases := []struct {
			name        string
			runAsUser   *int64
			seccomp     config.ShellSeccompProfile
			wantWarning string
		}{
			{
				name:        "nil runAsUser warns",
				runAsUser:   nil,
				seccomp:     config.ShellSeccompProfile{Type: "RuntimeDefault"},
				wantWarning: "runAsUser",
			},
			{
				name:        "explicit zero runAsUser does not warn",
				runAsUser:   workloadTestInt64Ptr(0),
				seccomp:     config.ShellSeccompProfile{Type: "RuntimeDefault"},
				wantWarning: "",
			},
			{
				name:        "explicit non-root identity does not warn",
				runAsUser:   workloadTestInt64Ptr(1000),
				seccomp:     config.ShellSeccompProfile{Type: "RuntimeDefault"},
				wantWarning: "",
			},
			{
				name:        "Unconfined warns without runAsUser warning",
				runAsUser:   workloadTestInt64Ptr(1000),
				seccomp:     config.ShellSeccompProfile{Type: "Unconfined"},
				wantWarning: "Unconfined",
			},
			{
				name:        "Localhost does not warn",
				runAsUser:   workloadTestInt64Ptr(1000),
				seccomp:     config.ShellSeccompProfile{Type: "Localhost", LocalhostProfile: "/etc/seccomp/shell.json"},
				wantWarning: "",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				logs := criLifecycleTestCaptureLogs(t)
				effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
					effective.CRI.InstanceName = "instance"
					effective.CRI.RunAsUser = tc.runAsUser
					effective.CRI.SeccompProfile = tc.seccomp
				})
				client := &criLifecycleTestClient{}
				service, err := newService(shellTestSnapshot(effective), client)
				require.NoError(t, err)
				require.NoError(t, service.Startup(t.Context()))
				assert.Equal(t, 1, client.callCount("ListPodSandboxes"))

				warnings := securityTestStartupWarnings(logs)
				if tc.wantWarning == "" {
					assert.Empty(t, warnings)
					return
				}
				require.Len(t, warnings, 1)
				assert.Contains(t, criLifecycleTestLogText(warnings[0]), tc.wantWarning)
			})
		}
	})
}

func TestShellInfoCRIEmptyDirAndImplicitTmp(t *testing.T) {
	base := t.TempDir()
	hostDir := filepath.Join(base, "host")
	require.NoError(t, os.Mkdir(hostDir, 0o755))
	root := filepath.Join(base, "empty-root")
	require.NoError(t, os.Mkdir(root, 0o700))

	decodeMounts := func(t *testing.T, output string) []map[string]any {
		t.Helper()
		var raw map[string]any
		require.NoError(t, json.Unmarshal([]byte(output), &raw))
		rawMounts, ok := raw["mounts"].([]any)
		require.True(t, ok)
		mounts := make([]map[string]any, 0, len(rawMounts))
		for _, rawMount := range rawMounts {
			mountMap, isMap := rawMount.(map[string]any)
			require.True(t, isMap)
			mounts = append(mounts, mountMap)
		}
		return mounts
	}

	t.Run("emptyDir and implicit tmp mounts omit hostPath and accessibility", func(t *testing.T) {
		effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.ReadOnlyRootFilesystem = true
			effective.CRI.EmptyDirRoot = root
			effective.CRI.Volumes = []config.ShellVolume{
				{Name: "data", HostPath: config.ShellHostPath{Path: hostDir, Type: "Directory"}},
				{Name: "scratch", EmptyDir: &config.ShellEmptyDir{}},
			}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{
				{Name: "data", MountPath: "/data"},
				{Name: "scratch", MountPath: "/scratch", ReadOnly: true},
			}
		})
		criFake := &serviceTestCRI{discovery: criDiscovery{Status: criStatusRunning}}
		service := serviceTestService(
			effective,
			criFake,
			criFake,
			filesystem.NewService([]string{base}),
		)
		output, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
		require.NoError(t, err)
		mounts := decodeMounts(t, output)
		require.Len(t, mounts, 3)

		assert.Len(t, mounts[0], 5)
		assert.Equal(t, "data", mounts[0]["name"])
		assert.Equal(t, hostDir, mounts[0]["host_path"])
		assert.NotContains(t, mounts[0], "empty_dir")
		assert.Equal(t, true, mounts[0]["filesystem_accessible"])

		assert.Len(t, mounts[1], 5)
		assert.Equal(t, "scratch", mounts[1]["name"])
		assert.NotContains(t, mounts[1], "host_path")
		assert.Equal(t, true, mounts[1]["empty_dir"])
		assert.Equal(t, "/scratch", mounts[1]["mount_path"])
		assert.Equal(t, true, mounts[1]["read_only"])
		assert.Equal(t, false, mounts[1]["filesystem_accessible"])

		assert.Len(t, mounts[2], 5)
		assert.Equal(t, implicitEmptyDirTmpVolumeName, mounts[2]["name"])
		assert.NotContains(t, mounts[2], "host_path")
		assert.Equal(t, true, mounts[2]["empty_dir"])
		assert.Equal(t, implicitEmptyDirTmpMountPath, mounts[2]["mount_path"])
		assert.Equal(t, false, mounts[2]["read_only"])
		assert.Equal(t, false, mounts[2]["filesystem_accessible"])
	})

	t.Run("no implicit tmp mount when root is writable", func(t *testing.T) {
		effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.EmptyDirRoot = root
			effective.CRI.Volumes = []config.ShellVolume{{Name: "scratch", EmptyDir: &config.ShellEmptyDir{}}}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{{Name: "scratch", MountPath: "/scratch"}}
		})
		criFake := &serviceTestCRI{discovery: criDiscovery{Status: criStatusRunning}}
		service := serviceTestService(effective, criFake, criFake, nil)
		output, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
		require.NoError(t, err)
		mounts := decodeMounts(t, output)
		require.Len(t, mounts, 1)
		assert.Equal(t, "scratch", mounts[0]["name"])
		assert.Equal(t, true, mounts[0]["empty_dir"])
	})
}
