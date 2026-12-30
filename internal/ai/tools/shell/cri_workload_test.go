package shell

import (
	"context"
	"errors"
	"fmt"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

var (
	workloadTestUIDPattern  = regexp.MustCompile(`^[0-9a-f]{32}$`)
	workloadTestHashPattern = regexp.MustCompile(`^sha256:[0-9a-f]{64}$`)
)

func workloadTestEffective(t *testing.T, mutate func(*config.ShellEnvironmentConfig)) config.ShellEffective {
	t.Helper()
	raw := config.DefaultShellConfig()
	raw.Enabled = true
	raw.CRI = &config.ShellGlobalCRIConfig{RuntimeEndpoint: "unix:///run/cri-dockerd.sock"}
	environment := config.ShellEnvironmentConfig{
		Runtime: "cri",
		CRI:     config.ShellCRIConfig{Image: "example.test/shell:1"},
	}
	if mutate != nil {
		mutate(&environment)
	}
	raw.Environments = map[string]config.ShellEnvironmentConfig{"cri": environment}
	snapshot, err := raw.Effective()
	require.NoError(t, err)
	return snapshot.Environments[snapshot.DefaultEnvironment]
}

func workloadTestModelFromEffective(t *testing.T, mutate func(*config.ShellEffective)) workloadModel {
	t.Helper()
	effective := workloadTestEffective(t, nil)
	if mutate != nil {
		mutate(&effective)
	}
	model, err := newWorkloadModel(effective)
	require.NoError(t, err)
	return model
}

func workloadTestModelFromRaw(t *testing.T, mutate func(*config.ShellEnvironmentConfig)) workloadModel {
	t.Helper()
	effective := workloadTestEffective(t, mutate)
	model, err := newWorkloadModel(effective)
	require.NoError(t, err)
	return model
}

func workloadTestHash(t *testing.T, effective config.ShellEffective) string {
	t.Helper()
	model, err := newWorkloadModel(effective)
	require.NoError(t, err)
	return model.ConfigHash()
}

func workloadTestStringPtr(value string) *string {
	return &value
}

func workloadTestInt64Ptr(value int64) *int64 {
	return &value
}

func workloadTestVolume(name, hostPath, hostPathType string) config.ShellVolume {
	return config.ShellVolume{
		Name: name,
		HostPath: config.ShellHostPath{
			Path: hostPath,
			Type: hostPathType,
		},
	}
}

func workloadTestMount(name, mountPath string, readOnly bool) config.ShellVolumeMount {
	return config.ShellVolumeMount{
		Name:      name,
		MountPath: mountPath,
		ReadOnly:  readOnly,
	}
}

func workloadTestExpectedContainer(instanceName string) *runtimeapi.Container {
	return &runtimeapi.Container{
		Metadata: &runtimeapi.ContainerMetadata{Name: containerName},
		Labels:   environmentLabels(instanceName, "cri"),
	}
}

type workloadTestContextKey struct{}

type workloadTestImageClient struct {
	status      *runtimeapi.Image
	statusErr   error
	pullErr     error
	statusCalls []string
	pullCalls   []string
	statusCtxs  []context.Context
	pullCtxs    []context.Context
}

var _ imageClient = (*workloadTestImageClient)(nil)

func (c *workloadTestImageClient) ImageStatus(ctx context.Context, image string) (*runtimeapi.Image, error) {
	c.statusCalls = append(c.statusCalls, image)
	c.statusCtxs = append(c.statusCtxs, ctx)
	return c.status, c.statusErr
}

func (c *workloadTestImageClient) PullImage(ctx context.Context, image string) (string, error) {
	c.pullCalls = append(c.pullCalls, image)
	c.pullCtxs = append(c.pullCtxs, ctx)
	return "pulled-image-ref", c.pullErr
}

func TestWorkloadIdentityAndOwnershipLabels(t *testing.T) {
	cases := []struct {
		name       string
		configured string
		botID      int64
		want       string
	}{
		{name: "configured wins", configured: "custom-shell", botID: 42, want: "custom-shell"},
		{name: "configured preserved verbatim", configured: " spaced ", botID: 42, want: " spaced "},
		{name: "positive bot id fallback", botID: 42, want: "bot-42"},
		{name: "zero bot id", botID: 0, want: ""},
		{name: "negative bot id", botID: -7, want: ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, effectiveInstanceName(tc.configured, tc.botID))
		})
	}

	labels := ownershipLabels("bot-42")
	assert.Equal(t, map[string]string{
		managedByLabelKey: managedByValue,
		componentLabelKey: componentValue,
		instanceLabelKey:  "bot-42",
	}, labels)

	labels["extra"] = "value"
	labels[instanceLabelKey] = "changed"
	fresh := ownershipLabels("bot-42")
	assert.Equal(t, map[string]string{
		managedByLabelKey: managedByValue,
		componentLabelKey: componentValue,
		instanceLabelKey:  "bot-42",
	}, fresh)
	assert.NotContains(t, fresh, "extra")

	envLabels := environmentLabels("bot-42", "cri")
	assert.Equal(t, map[string]string{
		managedByLabelKey:   managedByValue,
		componentLabelKey:   componentValue,
		instanceLabelKey:    "bot-42",
		environmentLabelKey: "cri",
	}, envLabels)
	envLabels["extra"] = "value"
	envLabels[environmentLabelKey] = "changed"
	freshEnv := environmentLabels("bot-42", "cri")
	assert.Equal(t, "cri", freshEnv[environmentLabelKey])
	assert.NotContains(t, freshEnv, "extra")
	assert.NotContains(t, fresh, "extra")
}

func TestExpectedWorkloadContainerPredicateAndFinder(t *testing.T) {
	const instance = "bot-42"

	t.Run("expected container", func(t *testing.T) {
		container := workloadTestExpectedContainer(instance)
		assert.True(t, isExpectedWorkloadContainer(container, instance, "cri"))
		container.Labels["extra"] = "ignored"
		assert.True(t, isExpectedWorkloadContainer(container, instance, "cri"))
	})

	rejectCases := []struct {
		name      string
		container func() *runtimeapi.Container
	}{
		{name: "nil container", container: func() *runtimeapi.Container { return nil }},
		{
			name: "nil metadata",
			container: func() *runtimeapi.Container {
				container := workloadTestExpectedContainer(instance)
				container.Metadata = nil
				return container
			},
		},
		{
			name: "different container name",
			container: func() *runtimeapi.Container {
				container := workloadTestExpectedContainer(instance)
				container.Metadata.Name = "other"
				return container
			},
		},
		{
			name: "nil labels",
			container: func() *runtimeapi.Container {
				container := workloadTestExpectedContainer(instance)
				container.Labels = nil
				return container
			},
		},
		{
			name: "missing managed-by label",
			container: func() *runtimeapi.Container {
				container := workloadTestExpectedContainer(instance)
				delete(container.Labels, managedByLabelKey)
				return container
			},
		},
		{
			name: "missing component label",
			container: func() *runtimeapi.Container {
				container := workloadTestExpectedContainer(instance)
				delete(container.Labels, componentLabelKey)
				return container
			},
		},
		{
			name: "missing instance label",
			container: func() *runtimeapi.Container {
				container := workloadTestExpectedContainer(instance)
				delete(container.Labels, instanceLabelKey)
				return container
			},
		},
		{
			name: "wrong managed-by value",
			container: func() *runtimeapi.Container {
				container := workloadTestExpectedContainer(instance)
				container.Labels[managedByLabelKey] = "other"
				return container
			},
		},
		{
			name: "wrong component value",
			container: func() *runtimeapi.Container {
				container := workloadTestExpectedContainer(instance)
				container.Labels[componentLabelKey] = "other"
				return container
			},
		},
		{
			name: "wrong instance value",
			container: func() *runtimeapi.Container {
				return workloadTestExpectedContainer("bot-7")
			},
		},
		{
			name: "missing environment label",
			container: func() *runtimeapi.Container {
				container := workloadTestExpectedContainer(instance)
				delete(container.Labels, environmentLabelKey)
				return container
			},
		},
		{
			name: "wrong environment value",
			container: func() *runtimeapi.Container {
				container := workloadTestExpectedContainer(instance)
				container.Labels[environmentLabelKey] = "other"
				return container
			},
		},
	}
	for _, tc := range rejectCases {
		t.Run(tc.name, func(t *testing.T) {
			assert.False(t, isExpectedWorkloadContainer(tc.container(), instance, "cri"))
		})
	}
}

func TestWorkloadSandboxName(t *testing.T) {
	assert.Equal(t, "kairo-python", workloadSandboxName("kairo", "python"))
	assert.Equal(t, "my-bot-dev-build", workloadSandboxName("My_Bot.Dev", "build"))
	assert.Equal(t, strings.Repeat("x", 59)+"-cri", workloadSandboxName(strings.Repeat("x", 63), "cri"))
	assert.Equal(t, strings.Repeat("x", 31)+"-"+strings.Repeat("y", 31),
		workloadSandboxName(strings.Repeat("x", 63), strings.Repeat("y", 63)))
	assert.Equal(t, "bot-build", workloadSandboxName("bot", "build"+strings.Repeat("-", 57)+"x"))
}

func TestWorkloadSandboxConfigMetadataUIDAndIsolation(t *testing.T) {
	const sentinel = "bot-env-sentinel-8f9c0a"
	t.Setenv("SHELL_WORKLOAD_BOT_SECRET", sentinel)

	model := workloadTestModelFromRaw(t, nil)
	first, err := model.NewSandboxConfig("bot-42")
	require.NoError(t, err)
	second, err := model.NewSandboxConfig("bot-42")
	require.NoError(t, err)

	require.NotNil(t, first.Metadata)
	assert.Equal(t, "bot-42-cri", first.Metadata.Name)
	assert.Equal(t, workloadNamespace, first.Metadata.Namespace)
	assert.Equal(t, uint32(1), first.Metadata.Attempt)
	assert.Regexp(t, workloadTestUIDPattern, first.Metadata.Uid)

	require.NotNil(t, second.Metadata)
	assert.Equal(t, first.Metadata.Name, second.Metadata.Name)
	assert.Regexp(t, workloadTestUIDPattern, second.Metadata.Uid)
	assert.NotEqual(t, first.Metadata.Uid, second.Metadata.Uid)

	assert.Equal(t, environmentLabels("bot-42", "cri"), first.Labels)
	assert.Equal(t, map[string]string{sandboxSeccompKey: "RuntimeDefault"}, first.Annotations)
	assert.Empty(t, first.Hostname)
	assert.Empty(t, first.LogDirectory)
	assert.Nil(t, first.DnsConfig)
	assert.Empty(t, first.PortMappings)
	assert.Nil(t, first.Windows)

	require.NotNil(t, first.Linux)
	require.NotNil(t, first.Linux.SecurityContext)
	require.NotNil(t, first.Linux.SecurityContext.NamespaceOptions)
	assert.Equal(t, runtimeapi.NamespaceMode_POD, first.Linux.SecurityContext.NamespaceOptions.Network)
	require.NotNil(t, first.Linux.SecurityContext.Seccomp)
	assert.Equal(t, runtimeapi.SecurityProfile_RuntimeDefault, first.Linux.SecurityContext.Seccomp.ProfileType)
	assert.NotEqual(t, runtimeapi.NamespaceMode_NODE, first.Linux.SecurityContext.NamespaceOptions.Network)
	assert.NotContains(t, first.String(), sentinel)
	assert.NotContains(t, first.String(), "SHELL_WORKLOAD_BOT_SECRET")

	first.Labels[instanceLabelKey] = "tampered"
	fresh, err := model.NewSandboxConfig("bot-42")
	require.NoError(t, err)
	assert.Equal(t, environmentLabels("bot-42", "cri"), fresh.Labels)
	assert.Equal(t, map[string]string{sandboxSeccompKey: "RuntimeDefault"}, fresh.Annotations)
	assert.NotEqual(t, fresh.Metadata.Uid, first.Metadata.Uid)

	existingMetadata := &runtimeapi.PodSandboxMetadata{
		Name:      "shell-existing",
		Uid:       "existing-uid",
		Namespace: "existing-namespace",
		Attempt:   3,
	}
	existing, err := model.NewSandboxConfigForExisting("bot-42", existingMetadata)
	require.NoError(t, err)
	require.NotNil(t, existing.Metadata)
	assert.Equal(t, "shell-existing", existing.Metadata.Name)
	assert.Equal(t, "existing-uid", existing.Metadata.Uid)
	assert.Equal(t, "existing-namespace", existing.Metadata.Namespace)
	assert.Equal(t, uint32(3), existing.Metadata.Attempt)
	assert.Equal(t, environmentLabels("bot-42", "cri"), existing.Labels)
	require.NotNil(t, existing.Linux)
	require.NotNil(t, existing.Linux.SecurityContext)
	require.NotNil(t, existing.Linux.SecurityContext.NamespaceOptions)
	assert.Equal(t, runtimeapi.NamespaceMode_POD, existing.Linux.SecurityContext.NamespaceOptions.Network)
	assert.Equal(t, map[string]string{sandboxSeccompKey: "RuntimeDefault"}, existing.Annotations)

	_, err = model.NewSandboxConfigForExisting("bot-42", nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "metadata or UID")
	_, err = model.NewSandboxConfigForExisting("bot-42", &runtimeapi.PodSandboxMetadata{Name: "shell-empty"})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "metadata or UID")
}

func TestEnsureImagePolicyMatrix(t *testing.T) {
	const testImage = "example.test/shell:1"
	statusErr := errors.New("runtime status unavailable")
	pullErr := errors.New("registry denied pull")
	ctx := context.WithValue(t.Context(), workloadTestContextKey{}, "marker")
	statusCtx, cancel := context.WithCancel(ctx)
	cancel()
	canceledErr := statusCtx.Err()

	cases := []struct {
		name            string
		policy          string
		status          *runtimeapi.Image
		statusErr       error
		pullErr         error
		wantErr         bool
		wantErrIs       error
		wantContains    []string
		wantNotContains []string
		wantStatusCalls int
		wantPullCalls   int
	}{
		{
			name:            "IfNotPresent present",
			policy:          workloadImagePullPolicyIfNotPresent,
			status:          &runtimeapi.Image{Id: "sha256:present"},
			wantStatusCalls: 1,
			wantPullCalls:   0,
		},
		{
			name:            "IfNotPresent absent pulls",
			policy:          workloadImagePullPolicyIfNotPresent,
			wantStatusCalls: 1,
			wantPullCalls:   1,
		},
		{
			name:            "IfNotPresent status error",
			policy:          workloadImagePullPolicyIfNotPresent,
			statusErr:       statusErr,
			wantErr:         true,
			wantErrIs:       statusErr,
			wantContains:    []string{"look up image", testImage, "local presence is unknown", "not pulled", "retry"},
			wantNotContains: []string{"not present on the runtime"},
			wantStatusCalls: 1,
			wantPullCalls:   0,
		},
		{
			name:            "IfNotPresent pull error",
			policy:          workloadImagePullPolicyIfNotPresent,
			pullErr:         pullErr,
			wantErr:         true,
			wantErrIs:       pullErr,
			wantContains:    []string{"pull image", testImage, "registry access", "retry"},
			wantStatusCalls: 1,
			wantPullCalls:   1,
		},
		{
			name:            "Always pulls without status lookup",
			policy:          workloadImagePullPolicyAlways,
			statusErr:       statusErr,
			wantStatusCalls: 0,
			wantPullCalls:   1,
		},
		{
			name:            "Always pull error",
			policy:          workloadImagePullPolicyAlways,
			pullErr:         pullErr,
			wantErr:         true,
			wantErrIs:       pullErr,
			wantContains:    []string{"pull image", testImage, "retry"},
			wantStatusCalls: 0,
			wantPullCalls:   1,
		},
		{
			name:            "Never present",
			policy:          workloadImagePullPolicyNever,
			status:          &runtimeapi.Image{Id: "sha256:present"},
			wantStatusCalls: 1,
			wantPullCalls:   0,
		},
		{
			name:            "Never absent",
			policy:          workloadImagePullPolicyNever,
			wantErr:         true,
			wantContains:    []string{testImage, workloadImagePullPolicyNever, "not present on the runtime", "pre-pull", workloadImagePullPolicyIfNotPresent, workloadImagePullPolicyAlways},
			wantNotContains: []string{"look up image"},
			wantStatusCalls: 1,
			wantPullCalls:   0,
		},
		{
			name:            "Never status error distinct from absence",
			policy:          workloadImagePullPolicyNever,
			statusErr:       statusErr,
			wantErr:         true,
			wantErrIs:       statusErr,
			wantContains:    []string{"look up image", testImage, "local presence is unknown", "not pulled", "retry"},
			wantNotContains: []string{"not present on the runtime"},
			wantStatusCalls: 1,
			wantPullCalls:   0,
		},
		{
			name:            "unknown policy",
			policy:          "Sometimes",
			wantErr:         true,
			wantContains:    []string{"shell.environments.cri.cri.imagePullPolicy", workloadImagePullPolicyIfNotPresent, workloadImagePullPolicyAlways, workloadImagePullPolicyNever, "Sometimes"},
			wantStatusCalls: 0,
			wantPullCalls:   0,
		},
		{
			name:            "empty policy",
			policy:          "",
			wantErr:         true,
			wantContains:    []string{"shell.environments.cri.cri.imagePullPolicy", workloadImagePullPolicyIfNotPresent, workloadImagePullPolicyAlways, workloadImagePullPolicyNever},
			wantStatusCalls: 0,
			wantPullCalls:   0,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			client := &workloadTestImageClient{
				status:    tc.status,
				statusErr: tc.statusErr,
				pullErr:   tc.pullErr,
			}
			err := ensureImage(ctx, client, "cri", testImage, tc.policy)
			if tc.wantErr {
				require.Error(t, err)
				if tc.wantErrIs != nil {
					assert.ErrorIs(t, err, tc.wantErrIs)
				}
				for _, substring := range tc.wantContains {
					assert.Contains(t, err.Error(), substring)
				}
				for _, substring := range tc.wantNotContains {
					assert.NotContains(t, err.Error(), substring)
				}
			} else {
				require.NoError(t, err)
			}
			assert.Len(t, client.statusCalls, tc.wantStatusCalls)
			assert.Len(t, client.pullCalls, tc.wantPullCalls)
			for _, image := range client.statusCalls {
				assert.Equal(t, testImage, image)
			}
			for _, image := range client.pullCalls {
				assert.Equal(t, testImage, image)
			}
			for _, recorded := range client.statusCtxs {
				assert.Equal(t, ctx, recorded)
			}
			for _, recorded := range client.pullCtxs {
				assert.Equal(t, ctx, recorded)
			}
		})
	}

	t.Run("canceled context is preserved and wrapped", func(t *testing.T) {
		client := &workloadTestImageClient{statusErr: canceledErr}
		err := ensureImage(statusCtx, client, "cri", testImage, workloadImagePullPolicyIfNotPresent)
		require.Error(t, err)
		assert.ErrorIs(t, err, context.Canceled)
		require.Len(t, client.statusCtxs, 1)
		assert.Equal(t, statusCtx, client.statusCtxs[0])
		assert.Empty(t, client.pullCalls)
	})

	t.Run("nil client rejected", func(t *testing.T) {
		err := ensureImage(ctx, nil, "cri", testImage, workloadImagePullPolicyIfNotPresent)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "image client is not configured")
	})
}

func TestWorkloadContainerConfigDefaultsAndResources(t *testing.T) {
	model := workloadTestModelFromRaw(t, nil)
	container := model.NewContainerConfig("bot-42")

	require.NotNil(t, container.Metadata)
	assert.Equal(t, containerName, container.Metadata.Name)
	assert.Equal(t, uint32(1), container.Metadata.Attempt)
	assert.Equal(t, environmentLabels("bot-42", "cri"), container.Labels)
	assert.Equal(t, map[string]string{configHashAnnotationKey: model.ConfigHash()}, container.Annotations)
	assert.Regexp(t, workloadTestHashPattern, model.ConfigHash())
	assert.Equal(t, "example.test/shell:1", model.Image())
	assert.Equal(t, workloadImagePullPolicyIfNotPresent, model.ImagePullPolicy())

	require.NotNil(t, container.Image)
	assert.Equal(t, "example.test/shell:1", container.Image.Image)
	assert.Empty(t, container.Command)
	assert.Empty(t, container.Args)
	assert.Empty(t, container.WorkingDir)
	assert.Empty(t, container.Envs)
	assert.Empty(t, container.Mounts)
	assert.Empty(t, container.LogPath)
	assert.False(t, container.Stdin)
	assert.False(t, container.StdinOnce)
	assert.False(t, container.Tty)
	assert.Nil(t, container.Windows)
	assert.Empty(t, container.Devices)
	assert.Empty(t, container.StopSignal)
	assert.Empty(t, container.CDIDevices)

	require.NotNil(t, container.Linux)
	require.NotNil(t, container.Linux.Resources)
	resources := container.Linux.Resources
	assert.Equal(t, int64(100000), resources.CpuPeriod)
	assert.Equal(t, int64(100000), resources.CpuQuota)
	assert.Equal(t, int64(1073741824), resources.MemoryLimitInBytes)
	assert.Equal(t, int64(1073741824), resources.MemorySwapLimitInBytes)
	assert.Zero(t, resources.CpuShares)
	assert.Zero(t, resources.OomScoreAdj)
	assert.Empty(t, resources.CpusetCpus)
	assert.Empty(t, resources.CpusetMems)
	assert.Empty(t, resources.HugepageLimits)
	assert.Nil(t, resources.Unified)

	require.NotNil(t, container.Linux.SecurityContext)
	security := container.Linux.SecurityContext
	require.NotNil(t, security.Capabilities)
	assert.Equal(t, []string{"ALL"}, security.Capabilities.DropCapabilities)
	assert.Empty(t, security.Capabilities.AddCapabilities)
	assert.Empty(t, security.Capabilities.AddAmbientCapabilities)
	assert.True(t, security.NoNewPrivs)
	assert.False(t, security.ReadonlyRootfs)
	assert.Nil(t, security.RunAsUser)
	assert.Nil(t, security.RunAsGroup)
	assert.False(t, security.Privileged)
	assert.Nil(t, security.NamespaceOptions)
	assert.Nil(t, security.SelinuxOptions)
	assert.Empty(t, security.RunAsUsername)
	assert.Empty(t, security.SupplementalGroups)
	require.NotNil(t, security.Seccomp)
	assert.Equal(t, runtimeapi.SecurityProfile_RuntimeDefault, security.Seccomp.ProfileType)
	assert.Empty(t, security.Seccomp.LocalhostRef)
	assert.Nil(t, security.Apparmor)
	assert.Empty(t, security.MaskedPaths)
	assert.Empty(t, security.ReadonlyPaths)

	container.Labels["extra"] = "tampered"
	container.Annotations[configHashAnnotationKey] = "tampered"
	fresh := model.NewContainerConfig("bot-42")
	assert.Equal(t, environmentLabels("bot-42", "cri"), fresh.Labels)
	assert.Equal(t, map[string]string{configHashAnnotationKey: model.ConfigHash()}, fresh.Annotations)

	t.Run("resource limit mapping", func(t *testing.T) {
		cases := []struct {
			name       string
			cpu        string
			memory     string
			wantPeriod int64
			wantQuota  int64
			wantMemory int64
		}{
			{
				name:       "defaults",
				wantPeriod: 100000,
				wantQuota:  100000,
				wantMemory: 1073741824,
			},
			{
				name:       "500m and 512Mi",
				cpu:        "500m",
				memory:     "512Mi",
				wantPeriod: 100000,
				wantQuota:  50000,
				wantMemory: 536870912,
			},
			{
				name:       "2 CPUs and unlimited memory",
				cpu:        "2",
				memory:     "0",
				wantPeriod: 100000,
				wantQuota:  200000,
				wantMemory: 0,
			},
			{
				name:       "unlimited CPU and 1Gi memory",
				cpu:        "0",
				memory:     "1Gi",
				wantPeriod: 0,
				wantQuota:  0,
				wantMemory: 1073741824,
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				model := workloadTestModelFromRaw(t, func(raw *config.ShellEnvironmentConfig) {
					if tc.cpu != "" {
						raw.CRI.Resources.Limits.CPU = workloadTestStringPtr(tc.cpu)
					}
					if tc.memory != "" {
						raw.CRI.Resources.Limits.Memory = workloadTestStringPtr(tc.memory)
					}
				})
				container := model.NewContainerConfig("bot-42")
				require.NotNil(t, container.Linux)
				require.NotNil(t, container.Linux.Resources)
				resources := container.Linux.Resources
				assert.Equal(t, tc.wantPeriod, resources.CpuPeriod)
				assert.Equal(t, tc.wantQuota, resources.CpuQuota)
				assert.Equal(t, tc.wantMemory, resources.MemoryLimitInBytes)
				assert.Equal(t, tc.wantMemory, resources.MemorySwapLimitInBytes)
				assert.Zero(t, resources.CpuShares)
				assert.Zero(t, resources.OomScoreAdj)
				assert.Empty(t, resources.CpusetCpus)
				assert.Empty(t, resources.CpusetMems)
				assert.Empty(t, resources.HugepageLimits)
				assert.Nil(t, resources.Unified)
			})
		}
	})
}

func TestWorkloadContainerConfigCommandArgsWorkingDirEnv(t *testing.T) {
	t.Run("command args override matrix", func(t *testing.T) {
		cases := []struct {
			name        string
			command     []string
			args        []string
			wantCommand []string
			wantArgs    []string
		}{
			{name: "both empty"},
			{
				name:        "command only",
				command:     []string{"sleep", "30"},
				wantCommand: []string{"sleep", "30"},
			},
			{
				name:     "args only",
				args:     []string{"-c", "printf '%s' \"$HOME\""},
				wantArgs: []string{"-c", "printf '%s' \"$HOME\""},
			},
			{
				name:        "both set with order and metacharacters",
				command:     []string{"/bin/sh", "-c"},
				args:        []string{"first", "two words", "$HOME", "line\nbreak"},
				wantCommand: []string{"/bin/sh", "-c"},
				wantArgs:    []string{"first", "two words", "$HOME", "line\nbreak"},
			},
			{
				name:        "explicit empty slices are omitted",
				command:     []string{},
				args:        []string{},
				wantCommand: nil,
				wantArgs:    nil,
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				model := workloadTestModelFromRaw(t, func(raw *config.ShellEnvironmentConfig) {
					raw.CRI.Command = tc.command
					raw.CRI.Args = tc.args
				})
				container := model.NewContainerConfig("bot-42")
				assert.Equal(t, tc.wantCommand, container.Command)
				assert.Equal(t, tc.wantArgs, container.Args)
				if tc.wantCommand == nil {
					assert.Nil(t, container.Command)
				}
				if tc.wantArgs == nil {
					assert.Nil(t, container.Args)
				}
			})
		}
	})

	t.Run("working dir mapping", func(t *testing.T) {
		model := workloadTestModelFromRaw(t, func(raw *config.ShellEnvironmentConfig) {
			raw.CRI.WorkingDir = "/workspace/sub"
		})
		container := model.NewContainerConfig("bot-42")
		assert.Equal(t, "/workspace/sub", container.WorkingDir)
	})

	t.Run("static env sorted without bot env or expansion", func(t *testing.T) {
		const sentinel = "bot-secret-sentinel-77c1"
		t.Setenv("SHELL_WORKLOAD_BOT_SECRET", sentinel)
		t.Setenv("PATH", "/host/path/sentinel")

		model := workloadTestModelFromRaw(t, func(raw *config.ShellEnvironmentConfig) {
			raw.CRI.Env = []config.ShellEnvVar{
				{Name: "ZED", Value: "last"},
				{Name: "ALPHA", Value: "first"},
				{Name: "EMPTY", Value: ""},
			}
		})
		container := model.NewContainerConfig("bot-42")

		require.Len(t, container.Envs, 3)
		assert.Equal(t, "ALPHA", container.Envs[0].Key)
		assert.Equal(t, []byte("first"), container.Envs[0].Value)
		assert.Equal(t, "EMPTY", container.Envs[1].Key)
		assert.Empty(t, container.Envs[1].Value)
		assert.NotNil(t, container.Envs[1].Value)
		assert.Equal(t, "ZED", container.Envs[2].Key)
		assert.Equal(t, []byte("last"), container.Envs[2].Value)

		for _, entry := range container.Envs {
			assert.NotContains(t, entry.Key, sentinel)
			assert.NotContains(t, string(entry.Value), sentinel)
		}
		assert.NotContains(t, container.Labels, sentinel)
		assert.NotContains(t, container.Annotations, sentinel)
		for _, value := range container.Labels {
			assert.NotContains(t, value, sentinel)
		}
		for _, value := range container.Annotations {
			assert.NotContains(t, value, sentinel)
		}
		assert.NotContains(t, container.Metadata.String(), sentinel)
		assert.NotContains(t, model.ConfigHash(), sentinel)
	})

	t.Run("model copies input slices and env", func(t *testing.T) {
		effective := workloadTestEffective(t, nil)
		effective.CRI.Command = []string{"echo"}
		effective.CRI.Env = []config.ShellEnvVar{{Name: "A", Value: "one"}}
		model, err := newWorkloadModel(effective)
		require.NoError(t, err)

		effective.CRI.Command[0] = "mutated"
		effective.CRI.Env[0].Value = "mutated"
		container := model.NewContainerConfig("bot-42")
		assert.Equal(t, []string{"echo"}, container.Command)
		require.Len(t, container.Envs, 1)
		assert.Equal(t, []byte("one"), container.Envs[0].Value)
	})
}

func TestWorkloadContainerConfigSecurityContext(t *testing.T) {
	t.Run("overrides and explicit capability if order", func(t *testing.T) {
		model := workloadTestModelFromRaw(t, func(raw *config.ShellEnvironmentConfig) {
			raw.CRI.SecurityContext.RunAsUser = workloadTestInt64Ptr(1000)
			raw.CRI.SecurityContext.RunAsGroup = workloadTestInt64Ptr(1000)
			raw.CRI.SecurityContext.AllowPrivilegeEscalation = true
			raw.CRI.SecurityContext.ReadOnlyRootFilesystem = true
			drop := []string{"NET_RAW", "ALL"}
			raw.CRI.SecurityContext.Capabilities.Drop = &drop
		})
		container := model.NewContainerConfig("bot-42")
		require.NotNil(t, container.Linux)
		require.NotNil(t, container.Linux.SecurityContext)
		security := container.Linux.SecurityContext

		require.NotNil(t, security.RunAsUser)
		assert.Equal(t, int64(1000), security.RunAsUser.Value)
		require.NotNil(t, security.RunAsGroup)
		assert.Equal(t, int64(1000), security.RunAsGroup.Value)
		assert.False(t, security.NoNewPrivs)
		assert.True(t, security.ReadonlyRootfs)
		require.NotNil(t, security.Capabilities)
		assert.Equal(t, []string{"NET_RAW", "ALL"}, security.Capabilities.DropCapabilities)
		assert.Empty(t, security.Capabilities.AddCapabilities)
		assert.Empty(t, security.Capabilities.AddAmbientCapabilities)
		assert.False(t, security.Privileged)
		assert.Nil(t, security.NamespaceOptions)
		assert.Nil(t, security.SelinuxOptions)
		assert.Empty(t, security.RunAsUsername)
		assert.Empty(t, security.SupplementalGroups)
		require.NotNil(t, security.Seccomp)
		assert.Equal(t, runtimeapi.SecurityProfile_RuntimeDefault, security.Seccomp.ProfileType)
		assert.Nil(t, security.Apparmor)
	})

	t.Run("zero user and group pointers are preserved", func(t *testing.T) {
		model := workloadTestModelFromRaw(t, func(raw *config.ShellEnvironmentConfig) {
			raw.CRI.SecurityContext.RunAsUser = workloadTestInt64Ptr(0)
			raw.CRI.SecurityContext.RunAsGroup = workloadTestInt64Ptr(0)
		})
		container := model.NewContainerConfig("bot-42")
		require.NotNil(t, container.Linux)
		require.NotNil(t, container.Linux.SecurityContext)
		security := container.Linux.SecurityContext
		require.NotNil(t, security.RunAsUser)
		assert.Zero(t, security.RunAsUser.Value)
		require.NotNil(t, security.RunAsGroup)
		assert.Zero(t, security.RunAsGroup.Value)
	})

	t.Run("user without group", func(t *testing.T) {
		model := workloadTestModelFromRaw(t, func(raw *config.ShellEnvironmentConfig) {
			raw.CRI.SecurityContext.RunAsUser = workloadTestInt64Ptr(1000)
		})
		container := model.NewContainerConfig("bot-42")
		require.NotNil(t, container.Linux)
		require.NotNil(t, container.Linux.SecurityContext)
		require.NotNil(t, container.Linux.SecurityContext.RunAsUser)
		assert.Equal(t, int64(1000), container.Linux.SecurityContext.RunAsUser.Value)
		assert.Nil(t, container.Linux.SecurityContext.RunAsGroup)
	})

	t.Run("explicit empty drop list", func(t *testing.T) {
		model := workloadTestModelFromRaw(t, func(raw *config.ShellEnvironmentConfig) {
			empty := []string{}
			raw.CRI.SecurityContext.Capabilities.Drop = &empty
		})
		container := model.NewContainerConfig("bot-42")
		require.NotNil(t, container.Linux)
		require.NotNil(t, container.Linux.SecurityContext)
		require.NotNil(t, container.Linux.SecurityContext.Capabilities)
		assert.NotNil(t, container.Linux.SecurityContext.Capabilities.DropCapabilities)
		assert.Empty(t, container.Linux.SecurityContext.Capabilities.DropCapabilities)
	})

	t.Run("nil drop defaults to ALL", func(t *testing.T) {
		model := workloadTestModelFromEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.DropCapabilities = nil
		})
		container := model.NewContainerConfig("bot-42")
		require.NotNil(t, container.Linux)
		require.NotNil(t, container.Linux.SecurityContext)
		require.NotNil(t, container.Linux.SecurityContext.Capabilities)
		assert.Equal(t, []string{"ALL"}, container.Linux.SecurityContext.Capabilities.DropCapabilities)
	})

	t.Run("model copies security pointers and drops", func(t *testing.T) {
		effective := workloadTestEffective(t, nil)
		effective.CRI.RunAsUser = workloadTestInt64Ptr(1000)
		effective.CRI.RunAsGroup = workloadTestInt64Ptr(2000)
		effective.CRI.DropCapabilities = []string{"NET_RAW"}
		model, err := newWorkloadModel(effective)
		require.NoError(t, err)

		*effective.CRI.RunAsUser = 7
		*effective.CRI.RunAsGroup = 8
		effective.CRI.DropCapabilities[0] = "ALL"
		container := model.NewContainerConfig("bot-42")
		security := container.Linux.SecurityContext
		require.NotNil(t, security.RunAsUser)
		require.NotNil(t, security.RunAsGroup)
		assert.Equal(t, int64(1000), security.RunAsUser.Value)
		assert.Equal(t, int64(2000), security.RunAsGroup.Value)
		assert.Equal(t, []string{"NET_RAW"}, security.Capabilities.DropCapabilities)
	})
}

func TestWorkloadContainerConfigMounts(t *testing.T) {
	model := workloadTestModelFromRaw(t, func(raw *config.ShellEnvironmentConfig) {
		raw.CRI.Volumes = []config.ShellVolume{
			workloadTestVolume("data", "/host/data", workloadHostPathTypeDirectory),
			workloadTestVolume("cache", "/host/cache", workloadHostPathTypeDirectoryOrCreate),
		}
		raw.CRI.VolumeMounts = []config.ShellVolumeMount{
			workloadTestMount("cache", "/var/cache", false),
			workloadTestMount("data", "/workspace/data", true),
			workloadTestMount("data", "/workspace/data/nested", false),
		}
	})
	container := model.NewContainerConfig("bot-42")

	require.Len(t, container.Mounts, 3)
	assert.Equal(t, "/var/cache", container.Mounts[0].ContainerPath)
	assert.Equal(t, "/host/cache", container.Mounts[0].HostPath)
	assert.False(t, container.Mounts[0].Readonly)

	assert.Equal(t, "/workspace/data", container.Mounts[1].ContainerPath)
	assert.Equal(t, "/host/data", container.Mounts[1].HostPath)
	assert.True(t, container.Mounts[1].Readonly)

	assert.Equal(t, "/workspace/data/nested", container.Mounts[2].ContainerPath)
	assert.Equal(t, "/host/data", container.Mounts[2].HostPath)
	assert.False(t, container.Mounts[2].Readonly)

	for _, mount := range container.Mounts {
		assert.False(t, mount.SelinuxRelabel)
		assert.Equal(t, runtimeapi.MountPropagation_PROPAGATION_PRIVATE, mount.Propagation)
		assert.Empty(t, mount.UidMappings)
		assert.Empty(t, mount.GidMappings)
		assert.False(t, mount.RecursiveReadOnly)
		assert.Nil(t, mount.Image)
		assert.Empty(t, mount.ImageSubPath)
		assert.Empty(t, mount.MountOptions)
	}
}

func TestConfigHashSensitivityExclusionsAndCanonicalization(t *testing.T) {
	baseEffective := workloadTestEffective(t, nil)
	baseModel, err := newWorkloadModel(baseEffective)
	require.NoError(t, err)
	baseHash := baseModel.ConfigHash()
	assert.Regexp(t, workloadTestHashPattern, baseHash)
	assert.Equal(t, baseHash, baseModel.ConfigHash())

	otherModel := workloadTestModelFromRaw(t, nil)
	assert.Equal(t, baseHash, otherModel.ConfigHash())

	t.Run("omitted defaults equal explicit defaults", func(t *testing.T) {
		explicit := workloadTestEffective(t, nil)
		assert.Equal(t, baseHash, workloadTestHash(t, explicit))

		omitted := workloadTestEffective(t, func(raw *config.ShellEnvironmentConfig) {
			raw.CRI.Resources.Limits.CPU = nil
			raw.CRI.Resources.Limits.Memory = nil
			raw.CRI.SecurityContext.Capabilities.Drop = nil
		})
		assert.Equal(t, baseHash, workloadTestHash(t, omitted))
	})

	t.Run("explicit zero and empty drop differ from defaults", func(t *testing.T) {
		cpuZero := workloadTestModelFromRaw(t, func(raw *config.ShellEnvironmentConfig) {
			raw.CRI.Resources.Limits.CPU = workloadTestStringPtr("0")
		})
		memoryZero := workloadTestModelFromRaw(t, func(raw *config.ShellEnvironmentConfig) {
			raw.CRI.Resources.Limits.Memory = workloadTestStringPtr("0")
		})
		emptyDrop := workloadTestModelFromRaw(t, func(raw *config.ShellEnvironmentConfig) {
			empty := []string{}
			raw.CRI.SecurityContext.Capabilities.Drop = &empty
		})
		assert.NotEqual(t, baseHash, cpuZero.ConfigHash())
		assert.NotEqual(t, baseHash, memoryZero.ConfigHash())
		assert.NotEqual(t, cpuZero.ConfigHash(), memoryZero.ConfigHash())
		assert.NotEqual(t, baseHash, emptyDrop.ConfigHash())
	})

	t.Run("included fields change the hash", func(t *testing.T) {
		cases := []struct {
			name   string
			mutate func(*config.ShellEffective)
		}{
			{name: "image", mutate: func(effective *config.ShellEffective) { effective.CRI.Image = "example.test/shell:2" }},
			{name: "command", mutate: func(effective *config.ShellEffective) { effective.CRI.Command = []string{"sh", "-c"} }},
			{name: "args", mutate: func(effective *config.ShellEffective) { effective.CRI.Args = []string{"echo"} }},
			{name: "working dir", mutate: func(effective *config.ShellEffective) { effective.CRI.WorkingDir = "/workspace" }},
			{
				name: "env",
				mutate: func(effective *config.ShellEffective) {
					effective.CRI.Env = []config.ShellEnvVar{{Name: "A", Value: "1"}}
				},
			},
			{name: "cpu limit", mutate: func(effective *config.ShellEffective) { effective.CRI.CPULimitMillis = 500 }},
			{name: "memory limit", mutate: func(effective *config.ShellEffective) { effective.CRI.MemoryLimitBytes = 1 }},
			{
				name: "run as user absent to zero",
				mutate: func(effective *config.ShellEffective) {
					effective.CRI.RunAsUser = workloadTestInt64Ptr(0)
				},
			},
			{
				name: "run as user value",
				mutate: func(effective *config.ShellEffective) {
					effective.CRI.RunAsUser = workloadTestInt64Ptr(1000)
				},
			},
			{
				name: "run as group",
				mutate: func(effective *config.ShellEffective) {
					effective.CRI.RunAsUser = workloadTestInt64Ptr(1000)
					effective.CRI.RunAsGroup = workloadTestInt64Ptr(1000)
				},
			},
			{
				name: "allow privilege escalation",
				mutate: func(effective *config.ShellEffective) {
					effective.CRI.AllowPrivilegeEscalation = true
				},
			},
			{
				name: "read only root filesystem",
				mutate: func(effective *config.ShellEffective) {
					effective.CRI.ReadOnlyRootFilesystem = true
				},
			},
			{
				name: "drop capabilities",
				mutate: func(effective *config.ShellEffective) {
					effective.CRI.DropCapabilities = []string{"NET_RAW"}
				},
			},
			{
				name: "empty drop capabilities",
				mutate: func(effective *config.ShellEffective) {
					effective.CRI.DropCapabilities = []string{}
				},
			},
			{
				name: "referenced volume and mount",
				mutate: func(effective *config.ShellEffective) {
					effective.CRI.Volumes = []config.ShellVolume{
						workloadTestVolume("data", "/host/data", workloadHostPathTypeDirectory),
					}
					effective.CRI.VolumeMounts = []config.ShellVolumeMount{
						workloadTestMount("data", "/data", false),
					}
				},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				effective := workloadTestEffective(t, nil)
				tc.mutate(&effective)
				hash := workloadTestHash(t, effective)
				assert.NotEqual(t, baseHash, hash)
			})
		}
	})

	t.Run("pair sensitivities", func(t *testing.T) {
		hashWith := func(mutate func(*config.ShellEffective)) string {
			effective := workloadTestEffective(t, nil)
			mutate(&effective)
			return workloadTestHash(t, effective)
		}

		commandAB := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.Command = []string{"a", "b"}
		})
		commandBA := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.Command = []string{"b", "a"}
		})
		assert.NotEqual(t, commandAB, commandBA)

		argsAB := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.Args = []string{"a", "b"}
		})
		argsBA := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.Args = []string{"b", "a"}
		})
		assert.NotEqual(t, argsAB, argsBA)

		envOne := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.Env = []config.ShellEnvVar{{Name: "A", Value: "one"}}
		})
		envTwo := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.Env = []config.ShellEnvVar{{Name: "A", Value: "two"}}
		})
		assert.NotEqual(t, envOne, envTwo)

		userZero := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.RunAsUser = workloadTestInt64Ptr(0)
		})
		userOne := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.RunAsUser = workloadTestInt64Ptr(1)
		})
		assert.NotEqual(t, userZero, userOne)

		withVolume := func(volumeName, hostPath, hostPathType string) string {
			return hashWith(func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume(volumeName, hostPath, hostPathType),
				}
				effective.CRI.VolumeMounts = []config.ShellVolumeMount{
					workloadTestMount(volumeName, "/data", false),
				}
			})
		}
		volumeBase := withVolume("data", "/host/a", workloadHostPathTypeDirectory)
		assert.NotEqual(t, volumeBase, withVolume("data", "/host/b", workloadHostPathTypeDirectory))
		assert.NotEqual(t, volumeBase, withVolume("data", "/host/a", workloadHostPathTypeDirectoryOrCreate))
		assert.NotEqual(t, volumeBase, withVolume("other", "/host/a", workloadHostPathTypeDirectory))

		withMount := func(mountPath string, readOnly bool) string {
			return hashWith(func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume("data", "/host/a", workloadHostPathTypeDirectory),
				}
				effective.CRI.VolumeMounts = []config.ShellVolumeMount{
					workloadTestMount("data", mountPath, readOnly),
				}
			})
		}
		assert.NotEqual(t, withMount("/data", false), withMount("/other", false))
		assert.NotEqual(t, withMount("/data", false), withMount("/data", true))
	})

	t.Run("excluded fields keep the hash stable", func(t *testing.T) {
		cases := []struct {
			name   string
			mutate func(*config.ShellEffective)
		}{
			{name: "runtime endpoint", mutate: func(effective *config.ShellEffective) { effective.CRI.RuntimeEndpoint = "unix:///other.sock" }},
			{name: "instance name", mutate: func(effective *config.ShellEffective) { effective.CRI.InstanceName = "custom" }},
			{name: "lifetime", mutate: func(effective *config.ShellEffective) {
				effective.CRI.Lifetime = 12345
				effective.CRI.LifetimeText = "12s"
			}},
			{name: "conflict policy", mutate: func(effective *config.ShellEffective) { effective.CRI.ConflictPolicy = "replace" }},
			{name: "runtime", mutate: func(effective *config.ShellEffective) { effective.Runtime = "host" }},
			{name: "shell", mutate: func(effective *config.ShellEffective) { effective.Shell = "sh" }},
			{name: "timeout", mutate: func(effective *config.ShellEffective) { effective.Timeout = 1234; effective.TimeoutText = "1s" }},
			{name: "max output bytes", mutate: func(effective *config.ShellEffective) { effective.MaxOutputBytes = 4096 }},
			{name: "host settings", mutate: func(effective *config.ShellEffective) { effective.Host.WorkingDir = "/tmp" }},
			{name: "image pull policy", mutate: func(effective *config.ShellEffective) { effective.CRI.ImagePullPolicy = workloadImagePullPolicyAlways }},
			{
				name: "unreferenced volume",
				mutate: func(effective *config.ShellEffective) {
					effective.CRI.Volumes = []config.ShellVolume{
						workloadTestVolume("unused", "/host/unused", workloadHostPathTypeDirectory),
					}
				},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				effective := workloadTestEffective(t, nil)
				tc.mutate(&effective)
				model, err := newWorkloadModel(effective)
				require.NoError(t, err)
				assert.Equal(t, baseHash, model.ConfigHash())
				if tc.name == "image pull policy" {
					assert.Equal(t, workloadImagePullPolicyAlways, model.ImagePullPolicy())
					assert.Equal(t, "example.test/shell:1", model.Image())
				}
			})
		}
	})

	t.Run("canonicalization ignores order except command and args", func(t *testing.T) {
		hashWith := func(mutate func(*config.ShellEffective)) string {
			effective := workloadTestEffective(t, nil)
			mutate(&effective)
			return workloadTestHash(t, effective)
		}

		envAB := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.Env = []config.ShellEnvVar{
				{Name: "A", Value: "1"},
				{Name: "B", Value: "2"},
			}
		})
		envBA := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.Env = []config.ShellEnvVar{
				{Name: "B", Value: "2"},
				{Name: "A", Value: "1"},
			}
		})
		assert.Equal(t, envAB, envBA)

		dropAB := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.DropCapabilities = []string{"ALL", "NET_RAW"}
		})
		dropBA := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.DropCapabilities = []string{"NET_RAW", "ALL"}
		})
		assert.Equal(t, dropAB, dropBA)

		volumesAB := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.Volumes = []config.ShellVolume{
				workloadTestVolume("data", "/host/data", workloadHostPathTypeDirectory),
				workloadTestVolume("cache", "/host/cache", workloadHostPathTypeDirectoryOrCreate),
			}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{
				workloadTestMount("data", "/data", false),
				workloadTestMount("cache", "/cache", true),
			}
		})
		volumesBA := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.Volumes = []config.ShellVolume{
				workloadTestVolume("cache", "/host/cache", workloadHostPathTypeDirectoryOrCreate),
				workloadTestVolume("data", "/host/data", workloadHostPathTypeDirectory),
			}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{
				workloadTestMount("data", "/data", false),
				workloadTestMount("cache", "/cache", true),
			}
		})
		assert.Equal(t, volumesAB, volumesBA)

		mountsAB := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.Volumes = []config.ShellVolume{
				workloadTestVolume("data", "/host/data", workloadHostPathTypeDirectory),
				workloadTestVolume("cache", "/host/cache", workloadHostPathTypeDirectoryOrCreate),
			}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{
				workloadTestMount("data", "/data", false),
				workloadTestMount("cache", "/cache", true),
			}
		})
		mountsBA := hashWith(func(effective *config.ShellEffective) {
			effective.CRI.Volumes = []config.ShellVolume{
				workloadTestVolume("data", "/host/data", workloadHostPathTypeDirectory),
				workloadTestVolume("cache", "/host/cache", workloadHostPathTypeDirectoryOrCreate),
			}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{
				workloadTestMount("cache", "/cache", true),
				workloadTestMount("data", "/data", false),
			}
		})
		assert.Equal(t, mountsAB, mountsBA)

		model := workloadTestModelFromEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.Env = []config.ShellEnvVar{
				{Name: "B", Value: "2"},
				{Name: "A", Value: "1"},
			}
			effective.CRI.DropCapabilities = []string{"NET_RAW", "ALL"}
			effective.CRI.Volumes = []config.ShellVolume{
				workloadTestVolume("cache", "/host/cache", workloadHostPathTypeDirectoryOrCreate),
				workloadTestVolume("data", "/host/data", workloadHostPathTypeDirectory),
			}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{
				workloadTestMount("cache", "/cache", true),
				workloadTestMount("data", "/data", false),
			}
		})
		container := model.NewContainerConfig("bot-42")
		assert.Equal(t, "A", container.Envs[0].Key)
		assert.Equal(t, "B", container.Envs[1].Key)
		assert.Equal(t, []string{"NET_RAW", "ALL"}, container.Linux.SecurityContext.Capabilities.DropCapabilities)
		require.Len(t, container.Mounts, 2)
		assert.Equal(t, "/cache", container.Mounts[0].ContainerPath)
		assert.Equal(t, "/data", container.Mounts[1].ContainerPath)
	})
}

func TestWorkloadMetadataNoEnvLeakAndNoProvisioning(t *testing.T) {
	const sentinel = "super-secret-env-sentinel-550e"
	t.Setenv("SHELL_WORKLOAD_BOT_SECRET", sentinel)

	base := t.TempDir()
	volumePath := filepath.Join(base, "created", "nested")
	effective := workloadTestEffective(t, func(raw *config.ShellEnvironmentConfig) {
		raw.CRI.Env = []config.ShellEnvVar{{Name: "SECRET", Value: sentinel}}
		raw.CRI.Volumes = []config.ShellVolume{
			workloadTestVolume("data", volumePath, workloadHostPathTypeDirectoryOrCreate),
		}
		raw.CRI.VolumeMounts = []config.ShellVolumeMount{
			workloadTestMount("data", "/data", false),
		}
	})
	model, err := newWorkloadModel(effective)
	require.NoError(t, err)

	hash := model.ConfigHash()
	assert.Regexp(t, workloadTestHashPattern, hash)
	assert.NotContains(t, hash, sentinel)

	sandbox, err := model.NewSandboxConfig("bot-42")
	require.NoError(t, err)
	container := model.NewContainerConfig("bot-42")

	assert.Equal(t, environmentLabels("bot-42", "cri"), sandbox.Labels)
	assert.Equal(t, map[string]string{sandboxSeccompKey: "RuntimeDefault"}, sandbox.Annotations)
	assert.Equal(t, environmentLabels("bot-42", "cri"), container.Labels)
	assert.Equal(t, map[string]string{configHashAnnotationKey: hash}, container.Annotations)

	for _, metadata := range []struct {
		name        string
		labels      map[string]string
		annotations map[string]string
	}{
		{name: "sandbox", labels: sandbox.Labels, annotations: sandbox.Annotations},
		{name: "container", labels: container.Labels, annotations: container.Annotations},
	} {
		for key, value := range metadata.labels {
			assert.NotContains(t, key, sentinel)
			assert.NotContains(t, value, sentinel)
		}
		for key, value := range metadata.annotations {
			assert.NotContains(t, key, sentinel)
			assert.NotContains(t, value, sentinel)
		}
		assert.NotContains(t, metadata.name, sentinel)
	}
	assert.NotContains(t, sandbox.String(), sentinel)
	assert.NotContains(t, container.Metadata.String(), sentinel)

	_, statErr := os.Stat(volumePath)
	require.Error(t, statErr)
	assert.True(t, errors.Is(statErr, fs.ErrNotExist))

	container.Envs[0].Value[0] = 'X'
	container.Linux.SecurityContext.Capabilities.DropCapabilities[0] = "TAMPERED"
	container.Mounts[0].HostPath = "/tampered"
	container.Annotations[configHashAnnotationKey] = "tampered"
	fresh := model.NewContainerConfig("bot-42")
	assert.Equal(t, []byte(sentinel), fresh.Envs[0].Value)
	assert.Equal(t, []string{"ALL"}, fresh.Linux.SecurityContext.Capabilities.DropCapabilities)
	require.Len(t, fresh.Mounts, 1)
	assert.Equal(t, volumePath, fresh.Mounts[0].HostPath)
	assert.Equal(t, hash, fresh.Annotations[configHashAnnotationKey])
	assert.Equal(t, hash, model.ConfigHash())
}

func TestProvisionVolumesBehaviorAndOrdering(t *testing.T) {
	t.Run("creates missing DirectoryOrCreate and preserves existing directory", func(t *testing.T) {
		base := t.TempDir()
		existing := filepath.Join(base, "existing")
		require.NoError(t, os.Mkdir(existing, 0o700))
		marker := filepath.Join(existing, "marker.txt")
		require.NoError(t, os.WriteFile(marker, []byte("keep"), 0o644))
		created := filepath.Join(base, "nested", "deeper")

		model := workloadTestModelFromEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.Volumes = []config.ShellVolume{
				workloadTestVolume("existing", existing, workloadHostPathTypeDirectory),
				workloadTestVolume("created", created, workloadHostPathTypeDirectoryOrCreate),
			}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{
				workloadTestMount("existing", "/existing", false),
				workloadTestMount("created", "/created", false),
			}
		})

		require.NoError(t, model.ProvisionVolumes())
		require.NoError(t, model.ProvisionVolumes())

		existingInfo, err := os.Stat(existing)
		require.NoError(t, err)
		assert.True(t, existingInfo.IsDir())
		assert.Equal(t, os.FileMode(0o700), existingInfo.Mode().Perm())
		content, err := os.ReadFile(marker)
		require.NoError(t, err)
		assert.Equal(t, []byte("keep"), content)

		createdInfo, err := os.Stat(created)
		require.NoError(t, err)
		assert.True(t, createdInfo.IsDir())
		assert.Equal(t, os.FileMode(0o755), createdInfo.Mode().Perm())
	})

	t.Run("missing Directory is rejected without creation", func(t *testing.T) {
		base := t.TempDir()
		missing := filepath.Join(base, "missing")
		model := workloadTestModelFromEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.Volumes = []config.ShellVolume{
				workloadTestVolume("data", missing, workloadHostPathTypeDirectory),
			}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{
				workloadTestMount("data", "/data", false),
			}
		})

		err := model.ProvisionVolumes()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "data")
		assert.Contains(t, err.Error(), missing)
		assert.Contains(t, err.Error(), workloadHostPathTypeDirectoryOrCreate)
		assert.Contains(t, err.Error(), "does not exist")
		_, statErr := os.Stat(missing)
		require.Error(t, statErr)
		assert.True(t, errors.Is(statErr, fs.ErrNotExist))
	})

	t.Run("existing non-directory is rejected for both hostPath types", func(t *testing.T) {
		for _, hostPathType := range []string{workloadHostPathTypeDirectory, workloadHostPathTypeDirectoryOrCreate} {
			t.Run(hostPathType, func(t *testing.T) {
				base := t.TempDir()
				filePath := filepath.Join(base, "not-a-dir")
				require.NoError(t, os.WriteFile(filePath, []byte("keep-file"), 0o644))
				model := workloadTestModelFromEffective(t, func(effective *config.ShellEffective) {
					effective.CRI.Volumes = []config.ShellVolume{
						workloadTestVolume("data", filePath, hostPathType),
					}
					effective.CRI.VolumeMounts = []config.ShellVolumeMount{
						workloadTestMount("data", "/data", false),
					}
				})

				err := model.ProvisionVolumes()
				require.Error(t, err)
				assert.Contains(t, err.Error(), "data")
				assert.Contains(t, err.Error(), filePath)
				assert.Contains(t, err.Error(), "not a directory")
				content, readErr := os.ReadFile(filePath)
				require.NoError(t, readErr)
				assert.Equal(t, []byte("keep-file"), content)
			})
		}
	})

	t.Run("DirectoryOrCreate parent file rejection is actionable", func(t *testing.T) {
		base := t.TempDir()
		parentFile := filepath.Join(base, "parent-file")
		require.NoError(t, os.WriteFile(parentFile, []byte("keep"), 0o644))
		nestedPath := filepath.Join(parentFile, "child")
		model := workloadTestModelFromEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.Volumes = []config.ShellVolume{
				workloadTestVolume("data", nestedPath, workloadHostPathTypeDirectoryOrCreate),
			}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{
				workloadTestMount("data", "/data", false),
			}
		})

		err := model.ProvisionVolumes()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "data")
		assert.Contains(t, err.Error(), nestedPath)
		assert.Contains(t, err.Error(), "not a directory")
		assert.Contains(t, err.Error(), "parent")
		content, readErr := os.ReadFile(parentFile)
		require.NoError(t, readErr)
		assert.Equal(t, []byte("keep"), content)
		_, statErr := os.Stat(nestedPath)
		require.Error(t, statErr)
	})

	t.Run("unreferenced volumes are not provisioned", func(t *testing.T) {
		base := t.TempDir()
		referenced := filepath.Join(base, "referenced")
		require.NoError(t, os.Mkdir(referenced, 0o755))
		unreferencedCreate := filepath.Join(base, "unreferenced-create")
		unreferencedMissing := filepath.Join(base, "unreferenced-missing")

		model := workloadTestModelFromEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.Volumes = []config.ShellVolume{
				workloadTestVolume("referenced", referenced, workloadHostPathTypeDirectory),
				workloadTestVolume("unused-create", unreferencedCreate, workloadHostPathTypeDirectoryOrCreate),
				workloadTestVolume("unused-missing", unreferencedMissing, workloadHostPathTypeDirectory),
			}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{
				workloadTestMount("referenced", "/referenced", false),
			}
		})

		require.NoError(t, model.ProvisionVolumes())
		for _, path := range []string{unreferencedCreate, unreferencedMissing} {
			_, err := os.Stat(path)
			require.Error(t, err)
			assert.True(t, errors.Is(err, fs.ErrNotExist))
		}
	})

	t.Run("configuration order determines the first provisioning error", func(t *testing.T) {
		base := t.TempDir()
		first := filepath.Join(base, "first")
		second := filepath.Join(base, "second")

		cases := []struct {
			name      string
			volumes   []config.ShellVolume
			mounts    []config.ShellVolumeMount
			wantPath  string
			otherPath string
		}{
			{
				name: "first order",
				volumes: []config.ShellVolume{
					workloadTestVolume("first", first, workloadHostPathTypeDirectory),
					workloadTestVolume("second", second, workloadHostPathTypeDirectory),
				},
				mounts: []config.ShellVolumeMount{
					workloadTestMount("first", "/first", false),
					workloadTestMount("second", "/second", false),
				},
				wantPath:  first,
				otherPath: second,
			},
			{
				name: "reversed order",
				volumes: []config.ShellVolume{
					workloadTestVolume("second", second, workloadHostPathTypeDirectory),
					workloadTestVolume("first", first, workloadHostPathTypeDirectory),
				},
				mounts: []config.ShellVolumeMount{
					workloadTestMount("first", "/first", false),
					workloadTestMount("second", "/second", false),
				},
				wantPath:  second,
				otherPath: first,
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				model := workloadTestModelFromEffective(t, func(effective *config.ShellEffective) {
					effective.CRI.Volumes = tc.volumes
					effective.CRI.VolumeMounts = tc.mounts
				})
				err := model.ProvisionVolumes()
				require.Error(t, err)
				assert.Contains(t, err.Error(), tc.wantPath)
				assert.NotContains(t, err.Error(), tc.otherPath)
			})
		}
	})

	t.Run("same volume mounted twice is provisioned once with shared path", func(t *testing.T) {
		base := t.TempDir()
		shared := filepath.Join(base, "shared")
		model := workloadTestModelFromEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.Volumes = []config.ShellVolume{
				workloadTestVolume("data", shared, workloadHostPathTypeDirectoryOrCreate),
			}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{
				workloadTestMount("data", "/data", false),
				workloadTestMount("data", "/data/nested", true),
			}
		})
		require.NoError(t, model.ProvisionVolumes())
		info, err := os.Stat(shared)
		require.NoError(t, err)
		assert.True(t, info.IsDir())
	})
}

func TestWorkloadValidationRejectsInvalidEffectiveConfig(t *testing.T) {
	cases := []struct {
		name         string
		mutate       func(*config.ShellEffective)
		wantContains []string
	}{
		{
			name:         "empty image",
			mutate:       func(effective *config.ShellEffective) { effective.CRI.Image = "" },
			wantContains: []string{"shell.environments.cri.cri.image", "empty"},
		},
		{
			name:         "image with NUL",
			mutate:       func(effective *config.ShellEffective) { effective.CRI.Image = "bad\x00image" },
			wantContains: []string{"shell.environments.cri.cri.image", "NUL"},
		},
		{
			name:         "unknown pull policy",
			mutate:       func(effective *config.ShellEffective) { effective.CRI.ImagePullPolicy = "Sometimes" },
			wantContains: []string{"shell.environments.cri.cri.imagePullPolicy", workloadImagePullPolicyIfNotPresent, workloadImagePullPolicyAlways, workloadImagePullPolicyNever},
		},
		{
			name:         "empty pull policy",
			mutate:       func(effective *config.ShellEffective) { effective.CRI.ImagePullPolicy = "" },
			wantContains: []string{"shell.environments.cri.cri.imagePullPolicy"},
		},
		{
			name:         "negative CPU limit",
			mutate:       func(effective *config.ShellEffective) { effective.CRI.CPULimitMillis = -1 },
			wantContains: []string{"shell.environments.cri.cri.resources.limits.cpu", "negative", "milli-CPU"},
		},
		{
			name: "CPU quota overflow",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.CPULimitMillis = math.MaxInt64/workloadCPUQuotaScale + 1
			},
			wantContains: []string{"shell.environments.cri.cri.resources.limits.cpu", "too large", "CRI CPU quota"},
		},
		{
			name:         "negative memory limit",
			mutate:       func(effective *config.ShellEffective) { effective.CRI.MemoryLimitBytes = -1 },
			wantContains: []string{"shell.environments.cri.cri.resources.limits.memory", "negative", "bytes"},
		},
		{
			name:         "relative working dir",
			mutate:       func(effective *config.ShellEffective) { effective.CRI.WorkingDir = "workspace" },
			wantContains: []string{"shell.environments.cri.cri.workingDir", "absolute"},
		},
		{
			name:         "working dir with NUL",
			mutate:       func(effective *config.ShellEffective) { effective.CRI.WorkingDir = "/work\x00dir" },
			wantContains: []string{"shell.environments.cri.cri.workingDir", "NUL"},
		},
		{
			name:         "command with NUL",
			mutate:       func(effective *config.ShellEffective) { effective.CRI.Command = []string{"sh", "echo\x00"} },
			wantContains: []string{"shell.environments.cri.cri.command[1]", "NUL"},
		},
		{
			name:         "args with NUL",
			mutate:       func(effective *config.ShellEffective) { effective.CRI.Args = []string{"\x00"} },
			wantContains: []string{"shell.environments.cri.cri.args[0]", "NUL"},
		},
		{
			name: "empty env name",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Env = []config.ShellEnvVar{{Name: "", Value: "x"}}
			},
			wantContains: []string{"shell.environments.cri.cri.env[0].name", "empty"},
		},
		{
			name: "env name with equals",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Env = []config.ShellEnvVar{{Name: "A=B", Value: "x"}}
			},
			wantContains: []string{"shell.environments.cri.cri.env[0].name", `"="`},
		},
		{
			name: "env name with NUL",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Env = []config.ShellEnvVar{{Name: "A\x00B", Value: "x"}}
			},
			wantContains: []string{"shell.environments.cri.cri.env[0].name", "NUL"},
		},
		{
			name: "env value with NUL",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Env = []config.ShellEnvVar{{Name: "A", Value: "x\x00y"}}
			},
			wantContains: []string{"shell.environments.cri.cri.env[0].value", "NUL"},
		},
		{
			name: "duplicate env name",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Env = []config.ShellEnvVar{
					{Name: "A", Value: "1"},
					{Name: "A", Value: "2"},
				}
			},
			wantContains: []string{"shell.environments.cri.cri.env[1].name", "duplicates", "shell.environments.cri.cri.env[0].name"},
		},
		{
			name: "empty drop capability",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.DropCapabilities = []string{""}
			},
			wantContains: []string{"shell.environments.cri.cri.securityContext.capabilities.drop[0]", "empty"},
		},
		{
			name: "drop capability with NUL",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.DropCapabilities = []string{"NET\x00RAW"}
			},
			wantContains: []string{"shell.environments.cri.cri.securityContext.capabilities.drop[0]", "NUL"},
		},
		{
			name: "duplicate drop capability",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.DropCapabilities = []string{"ALL", "ALL"}
			},
			wantContains: []string{"shell.environments.cri.cri.securityContext.capabilities.drop[1]", "duplicates", "drop[0]"},
		},
		{
			name: "negative run as user",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.RunAsUser = workloadTestInt64Ptr(-1)
			},
			wantContains: []string{"shell.environments.cri.cri.securityContext.runAsUser", "non-negative"},
		},
		{
			name: "negative run as group",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.RunAsUser = workloadTestInt64Ptr(1000)
				effective.CRI.RunAsGroup = workloadTestInt64Ptr(-1)
			},
			wantContains: []string{"shell.environments.cri.cri.securityContext.runAsGroup", "non-negative"},
		},
		{
			name: "run as group without user",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.RunAsGroup = workloadTestInt64Ptr(1000)
			},
			wantContains: []string{"shell.environments.cri.cri.securityContext.runAsGroup", "requires", "runAsUser"},
		},
		{
			name: "empty volume name",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume("", "/host/data", workloadHostPathTypeDirectory),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumes[0].name", "empty"},
		},
		{
			name: "volume name with NUL",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume("da\x00ta", "/host/data", workloadHostPathTypeDirectory),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumes[0].name", "NUL"},
		},
		{
			name: "duplicate volume name",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume("data", "/host/a", workloadHostPathTypeDirectory),
					workloadTestVolume("data", "/host/b", workloadHostPathTypeDirectory),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumes[1].name", "duplicates", "shell.environments.cri.cri.volumes[0].name"},
		},
		{
			name: "unsupported hostPath type",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume("data", "/host/data", "File"),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumes[0].hostPath.type", `"Directory"`, `"DirectoryOrCreate"`, `"File"`},
		},
		{
			name: "relative hostPath",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume("data", "host/data", workloadHostPathTypeDirectory),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumes[0].hostPath.path", "absolute"},
		},
		{
			name: "hostPath with NUL",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume("data", "/host\x00data", workloadHostPathTypeDirectory),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumes[0].hostPath.path", "NUL"},
		},
		{
			name: "unreferenced invalid volume still rejected",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume("unused", "relative/path", workloadHostPathTypeDirectory),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumes[0].hostPath.path", "absolute"},
		},
		{
			name: "mount with empty name",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.VolumeMounts = []config.ShellVolumeMount{
					workloadTestMount("", "/data", false),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumeMounts[0].name", "empty"},
		},
		{
			name: "mount unknown volume",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.VolumeMounts = []config.ShellVolumeMount{
					workloadTestMount("missing", "/data", false),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumeMounts[0].name", "unknown volume", `"missing"`, "shell.environments.cri.cri.volumes"},
		},
		{
			name: "relative mount path",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume("data", "/host/data", workloadHostPathTypeDirectory),
				}
				effective.CRI.VolumeMounts = []config.ShellVolumeMount{
					workloadTestMount("data", "data", false),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumeMounts[0].mountPath", "absolute"},
		},
		{
			name: "mount path with NUL",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume("data", "/host/data", workloadHostPathTypeDirectory),
				}
				effective.CRI.VolumeMounts = []config.ShellVolumeMount{
					workloadTestMount("data", "/da\x00ta", false),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumeMounts[0].mountPath", "NUL"},
		},
		{
			name: "duplicate mount path",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume("data", "/host/data", workloadHostPathTypeDirectory),
				}
				effective.CRI.VolumeMounts = []config.ShellVolumeMount{
					workloadTestMount("data", "/data", false),
					workloadTestMount("data", "/data", true),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumeMounts[1].mountPath", "duplicates", "shell.environments.cri.cri.volumeMounts[0].mountPath"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			effective := workloadTestEffective(t, nil)
			tc.mutate(&effective)
			model, err := newWorkloadModel(effective)
			require.Error(t, err)
			for _, substring := range tc.wantContains {
				assert.Contains(t, err.Error(), substring)
			}
			assert.Zero(t, model)
		})
	}

	t.Run("invalid model performs no provisioning", func(t *testing.T) {
		base := t.TempDir()
		volumePath := filepath.Join(base, "must-not-create")
		effective := workloadTestEffective(t, nil)
		effective.CRI.Image = ""
		effective.CRI.Volumes = []config.ShellVolume{
			workloadTestVolume("data", volumePath, workloadHostPathTypeDirectoryOrCreate),
		}
		effective.CRI.VolumeMounts = []config.ShellVolumeMount{
			workloadTestMount("data", "/data", false),
		}
		_, err := newWorkloadModel(effective)
		require.Error(t, err)
		_, statErr := os.Stat(volumePath)
		require.Error(t, statErr)
		assert.True(t, errors.Is(statErr, fs.ErrNotExist))
	})

	t.Run("validation errors do not include configured env value", func(t *testing.T) {
		const secret = "env-secret-value-do-not-echo-93ab"
		effective := workloadTestEffective(t, nil)
		effective.CRI.Env = []config.ShellEnvVar{
			{Name: "A", Value: secret},
			{Name: "A", Value: "second"},
		}
		_, err := newWorkloadModel(effective)
		require.Error(t, err)
		assert.NotContains(t, err.Error(), secret)
		assert.NotContains(t, err.Error(), "second")
	})
}

func TestWorkloadModelDoesNotReadBotEnvironment(t *testing.T) {
	const sentinel = "environment-sentinel-4b9e"
	t.Setenv("SHELL_WORKLOAD_BOT_SECRET", sentinel)
	effective := workloadTestEffective(t, func(raw *config.ShellEnvironmentConfig) {
		raw.CRI.Command = []string{"true"}
	})
	model, err := newWorkloadModel(effective)
	require.NoError(t, err)
	container := model.NewContainerConfig("bot-42")
	assert.Empty(t, container.Envs)
	assert.NotContains(t, container.String(), sentinel)
	assert.NotContains(t, container.String(), "SHELL_WORKLOAD_BOT_SECRET")
	hash := model.ConfigHash()
	assert.True(t, strings.HasPrefix(hash, "sha256:"))
	_, err = model.NewSandboxConfig("bot-42")
	require.NoError(t, err)
}

func TestWorkloadErrorMessagesAreActionable(t *testing.T) {
	effective := workloadTestEffective(t, nil)
	effective.Name = "development"
	effective.CRI.Volumes = []config.ShellVolume{
		workloadTestVolume("data", "relative/path", workloadHostPathTypeDirectory),
	}
	_, err := newWorkloadModel(effective)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "shell.environments.development.cri.volumes[0].hostPath.path")
	assert.Contains(t, err.Error(), "absolute")
	assert.Contains(t, err.Error(), fmt.Sprintf("%q", "relative/path"))

	model := workloadTestModelFromEffective(t, nil)
	container := model.NewContainerConfig("bot-42")
	assert.Equal(t, "bot-42", container.Labels[instanceLabelKey])
}

func TestWorkloadRejectsInvalidUTF8Strings(t *testing.T) {
	invalid := string([]byte{0xff})

	cases := []struct {
		name         string
		mutate       func(*config.ShellEffective)
		wantContains []string
	}{
		{
			name:         "image",
			mutate:       func(effective *config.ShellEffective) { effective.CRI.Image = invalid },
			wantContains: []string{"shell.environments.cri.cri.image", "UTF-8"},
		},
		{
			name: "command",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Command = []string{"echo", invalid}
			},
			wantContains: []string{"shell.environments.cri.cri.command[1]", "UTF-8"},
		},
		{
			name: "args",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Args = []string{invalid}
			},
			wantContains: []string{"shell.environments.cri.cri.args[0]", "UTF-8"},
		},
		{
			name: "working dir",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.WorkingDir = string([]byte{'/', 'w', 'o', 'r', 'k', '/', 0xff})
			},
			wantContains: []string{"shell.environments.cri.cri.workingDir", "UTF-8"},
		},
		{
			name: "env name",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Env = []config.ShellEnvVar{{Name: invalid, Value: "ok"}}
			},
			wantContains: []string{"shell.environments.cri.cri.env[0].name", "UTF-8"},
		},
		{
			name: "env value",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Env = []config.ShellEnvVar{{Name: "A", Value: invalid}}
			},
			wantContains: []string{"shell.environments.cri.cri.env[0].value", "UTF-8"},
		},
		{
			name: "drop capability",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.DropCapabilities = []string{invalid}
			},
			wantContains: []string{"shell.environments.cri.cri.securityContext.capabilities.drop[0]", "UTF-8"},
		},
		{
			name: "volume name",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume(invalid, "/host/data", workloadHostPathTypeDirectory),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumes[0].name", "UTF-8"},
		},
		{
			name: "volume host path",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume("data", string([]byte{'/', 0xff}), workloadHostPathTypeDirectory),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumes[0].hostPath.path", "UTF-8"},
		},
		{
			name: "mount path",
			mutate: func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					workloadTestVolume("data", "/host/data", workloadHostPathTypeDirectory),
				}
				effective.CRI.VolumeMounts = []config.ShellVolumeMount{
					workloadTestMount("data", string([]byte{'/', 0xff}), false),
				}
			},
			wantContains: []string{"shell.environments.cri.cri.volumeMounts[0].mountPath", "UTF-8"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			effective := workloadTestEffective(t, nil)
			tc.mutate(&effective)
			model, err := newWorkloadModel(effective)
			require.Error(t, err)
			for _, substring := range tc.wantContains {
				assert.Contains(t, err.Error(), substring)
			}
			assert.Zero(t, model)
		})
	}

	t.Run("distinct invalid env values are rejected before hashing", func(t *testing.T) {
		for _, raw := range []string{string([]byte{0xff}), string([]byte{0xfe})} {
			effective := workloadTestEffective(t, nil)
			effective.CRI.Env = []config.ShellEnvVar{{Name: "A", Value: raw}}
			_, err := newWorkloadModel(effective)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "shell.environments.cri.cri.env[0].value")
			assert.Contains(t, err.Error(), "UTF-8")
			assert.NotContains(t, err.Error(), raw)
		}
	})

	t.Run("sandbox config rejects invalid UTF-8 instance name", func(t *testing.T) {
		model := workloadTestModelFromRaw(t, nil)
		cfg, err := model.NewSandboxConfig(invalid)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "instance name")
		assert.Contains(t, err.Error(), "UTF-8")
		assert.Nil(t, cfg)
	})

	t.Run("valid UTF-8 remains accepted and mapped", func(t *testing.T) {
		effective := workloadTestEffective(t, nil)
		effective.CRI.WorkingDir = "/tmp/世界"
		effective.CRI.Env = []config.ShellEnvVar{{Name: "GREETING", Value: "héllo-世界"}}
		model, err := newWorkloadModel(effective)
		require.NoError(t, err)
		container := model.NewContainerConfig("bot-42")
		assert.Equal(t, "/tmp/世界", container.WorkingDir)
		require.Len(t, container.Envs, 1)
		assert.Equal(t, []byte("héllo-世界"), container.Envs[0].Value)
	})
}
