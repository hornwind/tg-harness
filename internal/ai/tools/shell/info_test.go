package shell

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/filesystem"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type shellInfoTestMount struct {
	Name                 string `json:"name"`
	HostPath             string `json:"host_path"`
	EmptyDir             bool   `json:"empty_dir"`
	MountPath            string `json:"mount_path"`
	ReadOnly             bool   `json:"read_only"`
	FilesystemAccessible bool   `json:"filesystem_accessible"`
}

type shellInfoTestDocument struct {
	Environment       string               `json:"environment"`
	Description       string               `json:"description"`
	Runtime           string               `json:"runtime"`
	Shell             string               `json:"shell"`
	Timeout           string               `json:"timeout"`
	MaxOutputBytes    int                  `json:"max_output_bytes"`
	Image             string               `json:"image"`
	WorkingDir        string               `json:"working_dir"`
	Lifetime          string               `json:"lifetime"`
	ContainerStatus   string               `json:"container_status"`
	RecreationPending bool                 `json:"recreation_pending"`
	Mounts            []shellInfoTestMount `json:"mounts"`
}

func TestShellInfoHostExactFieldsAndWorkingDirectory(t *testing.T) {
	t.Run("default host fields", func(t *testing.T) {
		effective := serviceTestHostEffective(t, nil)
		service := serviceTestService(effective, &serviceTestRuntime{}, nil, nil)
		output, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
		require.NoError(t, err)
		var raw map[string]any
		require.NoError(t, json.Unmarshal([]byte(output), &raw))
		assert.Len(t, raw, 6)
		assert.Equal(t, "host", raw["environment"])
		assert.Equal(t, "host", raw["runtime"])
		assert.Equal(t, "bash", raw["shell"])
		assert.Equal(t, "60s", raw["timeout"])
		assert.EqualValues(t, 32768, raw["max_output_bytes"])
		cwd, err := os.Getwd()
		require.NoError(t, err)
		assert.Equal(t, cwd, raw["working_dir"])
	})

	t.Run("exact host fields for configured values", func(t *testing.T) {
		missingWorkingDir := filepath.Join(t.TempDir(), "missing", "directory")
		effective := serviceTestHostEffective(t, func(effective *config.ShellEffective) {
			effective.Shell = "sh"
			effective.TimeoutText = "45s"
			effective.MaxOutputBytes = 4096
			effective.Host.WorkingDir = missingWorkingDir
		})
		criSpy := &serviceTestCRI{discovery: criDiscovery{Status: criStatusRunning}}
		service := serviceTestService(effective, &serviceTestRuntime{}, criSpy, nil)

		output, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
		require.NoError(t, err)

		var raw map[string]any
		require.NoError(t, json.Unmarshal([]byte(output), &raw))
		assert.Len(t, raw, 6)
		assert.Equal(t, "host", raw["environment"])
		assert.Equal(t, "host", raw["runtime"])
		assert.Equal(t, "sh", raw["shell"])
		assert.Equal(t, "45s", raw["timeout"])
		assert.EqualValues(t, 4096, raw["max_output_bytes"])
		assert.Equal(t, missingWorkingDir, raw["working_dir"])
		assert.Zero(t, criSpy.discoverCalls.Load(), "host shell_info must not touch CRI")

		_, statErr := os.Stat(missingWorkingDir)
		assert.True(t, os.IsNotExist(statErr), "shell_info must not probe or create the working directory")
	})

	t.Run("working directory resolution without existence checks", func(t *testing.T) {
		cwd, err := os.Getwd()
		require.NoError(t, err)
		relative := filepath.Join("relative", "nested")
		cleanedAbsolute := "/nonexistent/../cleaned/shell-dir"

		for _, tc := range []struct {
			name       string
			configured string
			want       string
		}{
			{name: "empty uses process cwd", configured: "", want: cwd},
			{name: "relative resolves against process cwd", configured: relative, want: filepath.Join(cwd, relative)},
			{name: "absolute is cleaned without probing", configured: cleanedAbsolute, want: filepath.Clean(cleanedAbsolute)},
		} {
			t.Run(tc.name, func(t *testing.T) {
				effective := serviceTestHostEffective(t, func(effective *config.ShellEffective) {
					effective.Host.WorkingDir = tc.configured
				})
				service := serviceTestService(effective, &serviceTestRuntime{}, nil, nil)
				output, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
				require.NoError(t, err)
				var decoded shellInfoTestDocument
				require.NoError(t, json.Unmarshal([]byte(output), &decoded))
				assert.Equal(t, tc.want, decoded.WorkingDir)
			})
		}
	})

	t.Run("malformed and unauthorized arguments return errors before inspection", func(t *testing.T) {
		criSpy := &serviceTestCRI{discovery: criDiscovery{Status: criStatusRunning}}
		service := serviceTestService(serviceTestHostEffective(t, nil), &serviceTestRuntime{}, criSpy, nil)

		for _, input := range []string{"", "not-json", "[]", `{"path":"x"}`} {
			_, err := service.ShellInfo(t.Context(), input)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "shell_info")
			assert.Contains(t, err.Error(), "environment")
		}
		assert.Zero(t, criSpy.discoverCalls.Load())

		wikiCtx := requeststate.WithToolScope(t.Context(), requeststate.ScopeWiki)
		_, err := service.ShellInfo(wikiCtx, `{"path":"x"}`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "not available on this execution surface")
		assert.NotContains(t, err.Error(), "takes no parameters")
	})
}

func TestShellInfoOverviewHostWorkingDirUsesConfiguredValueOnly(t *testing.T) {
	effective := serviceTestHostEffective(t, func(effective *config.ShellEffective) {
		effective.Host.WorkingDir = ""
	})
	service := serviceTestService(effective, &serviceTestRuntime{}, nil, nil)

	output, err := service.ShellInfo(t.Context(), "{}")
	require.NoError(t, err)
	var raw struct {
		DefaultEnvironment string `json:"default_environment"`
		Environments       map[string]struct {
			WorkingDir string `json:"working_dir"`
		} `json:"environments"`
	}
	require.NoError(t, json.Unmarshal([]byte(output), &raw))
	assert.Equal(t, "host", raw.DefaultEnvironment)
	entry, ok := raw.Environments["host"]
	require.True(t, ok)
	assert.Empty(t, entry.WorkingDir, "overview must report the configured host working_dir, not an effective path")
}

func TestShellInfoCRIExactFieldsMountsAndOmissions(t *testing.T) {
	base := t.TempDir()
	allowedRoot := filepath.Join(base, "allowed")
	workspace := filepath.Join(allowedRoot, "workspace")
	outside := filepath.Join(base, "outside")
	require.NoError(t, os.MkdirAll(workspace, 0o755))
	require.NoError(t, os.MkdirAll(outside, 0o755))

	effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
		effective.Shell = "bash"
		effective.TimeoutText = "60s"
		effective.MaxOutputBytes = 32768
		effective.CRI.Image = "example/shell:test"
		effective.CRI.WorkingDir = "/workspace"
		effective.CRI.LifetimeText = "24h"
		effective.CRI.Env = []config.ShellEnvVar{
			{Name: "ENV_NAME_SENTINEL", Value: "env-value-sentinel"},
		}
		effective.CRI.InstanceName = "instance-name-sentinel"
		effective.CRI.RuntimeEndpoint = "unix:///tmp/endpoint-sentinel.sock"
		effective.CRI.Volumes = []config.ShellVolume{
			{
				Name:     "readonly",
				HostPath: config.ShellHostPath{Path: outside, Type: "Directory"},
			},
			{
				Name:     "workspace",
				HostPath: config.ShellHostPath{Path: workspace, Type: "Directory"},
			},
		}
		effective.CRI.VolumeMounts = []config.ShellVolumeMount{
			{Name: "readonly", MountPath: "/ro", ReadOnly: true},
			{Name: "workspace", MountPath: "/workspace", ReadOnly: false},
		}
	})
	criFake := &serviceTestCRI{
		discovery: criDiscovery{Status: criStatusRunning, RecreationPending: false},
	}
	service := serviceTestService(
		effective,
		criFake,
		criFake,
		filesystem.NewService([]string{allowedRoot}),
	)

	output, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
	require.NoError(t, err)

	var raw map[string]any
	require.NoError(t, json.Unmarshal([]byte(output), &raw))
	assert.Len(t, raw, 11)

	var document shellInfoTestDocument
	require.NoError(t, json.Unmarshal([]byte(output), &document))
	assert.Equal(t, "cri", document.Runtime)
	assert.Equal(t, "bash", document.Shell)
	assert.Equal(t, "60s", document.Timeout)
	assert.Equal(t, 32768, document.MaxOutputBytes)
	assert.Equal(t, "example/shell:test", document.Image)
	assert.Equal(t, "/workspace", document.WorkingDir)
	assert.Equal(t, "24h", document.Lifetime)
	assert.Equal(t, "running", document.ContainerStatus)
	assert.False(t, document.RecreationPending)
	require.Len(t, document.Mounts, 2)

	assert.Equal(t, shellInfoTestMount{
		Name:                 "readonly",
		HostPath:             outside,
		MountPath:            "/ro",
		ReadOnly:             true,
		FilesystemAccessible: false,
	}, document.Mounts[0])
	assert.Equal(t, shellInfoTestMount{
		Name:                 "workspace",
		HostPath:             workspace,
		MountPath:            "/workspace",
		ReadOnly:             false,
		FilesystemAccessible: true,
	}, document.Mounts[1])

	rawMounts, ok := raw["mounts"].([]any)
	require.True(t, ok)
	require.Len(t, rawMounts, 2)
	for _, rawMount := range rawMounts {
		mountMap, isMap := rawMount.(map[string]any)
		require.True(t, isMap)
		assert.Len(t, mountMap, 5)
	}

	for _, sentinel := range []string{
		"env-value-sentinel",
		"ENV_NAME_SENTINEL",
		"instance-name-sentinel",
		"endpoint-sentinel",
		"Python",
	} {
		assert.NotContains(t, output, sentinel)
	}

	assert.Equal(t, int64(1), criFake.discoverCalls.Load())
	assert.Zero(t, criFake.startupCalls.Load())
	assert.Equal(t, 0, criFake.runtime.callCount())
}

func TestShellInfoCRIStatusRecreationMatrix(t *testing.T) {
	cases := []struct {
		name        string
		status      criStatus
		pending     bool
		conflictPol string
	}{
		{name: "running", status: criStatusRunning, pending: false},
		{name: "expired", status: criStatusExpired, pending: true},
		{name: "outdated", status: criStatusOutdated, pending: true},
		{name: "stopped", status: criStatusStopped, pending: true},
		{name: "unready", status: criStatusUnready, pending: true},
		{name: "missing", status: criStatusMissing, pending: true},
		{name: "conflict error", status: criStatusConflict, pending: false, conflictPol: "Error"},
		{name: "conflict recreate", status: criStatusConflict, pending: true, conflictPol: "Recreate"},
		{name: "unavailable", status: criStatusUnavailable, pending: false},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
				if tc.conflictPol != "" {
					effective.CRI.ConflictPolicy = tc.conflictPol
				}
			})
			discovery := criDiscovery{Status: tc.status, RecreationPending: tc.pending}
			if tc.status == criStatusUnavailable {
				discovery.Err = errors.New("CRI connect/discovery failed: endpoint-sentinel")
			}
			criFake := &serviceTestCRI{discovery: discovery}
			service := serviceTestService(effective, criFake, criFake, nil)

			output, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
			require.NoError(t, err)

			var document shellInfoTestDocument
			require.NoError(t, json.Unmarshal([]byte(output), &document))
			assert.Equal(t, string(tc.status), document.ContainerStatus)
			assert.Equal(t, tc.pending, document.RecreationPending)
			assert.NotContains(t, output, "endpoint-sentinel")
			assert.NotContains(t, output, "bot-0")

			assert.Equal(t, int64(1), criFake.discoverCalls.Load())
			assert.Zero(t, criFake.startupCalls.Load())
			assert.Equal(t, 0, criFake.runtime.callCount())
		})
	}
}

func TestShellInfoCRIFilesystemAccessibleMatrix(t *testing.T) {
	_ = criLifecycleTestCaptureLogs(t)
	base := t.TempDir()
	allowed := filepath.Join(base, "allowed")
	sub := filepath.Join(allowed, "sub")
	outside := filepath.Join(base, "outside")
	require.NoError(t, os.MkdirAll(sub, 0o755))
	require.NoError(t, os.MkdirAll(outside, 0o755))

	for _, tc := range []struct {
		name       string
		fsService  *filesystem.Service
		hostPath   string
		accessibly bool
	}{
		{
			name:       "filesystem disabled",
			fsService:  nil,
			hostPath:   sub,
			accessibly: false,
		},
		{
			name:       "empty allowed roots",
			fsService:  filesystem.NewService(nil),
			hostPath:   allowed,
			accessibly: false,
		},
		{
			name:       "invalid allowed roots",
			fsService:  filesystem.NewService([]string{filepath.Join(base, "missing-root")}),
			hostPath:   allowed,
			accessibly: false,
		},
		{
			name:       "mount outside allowed root",
			fsService:  filesystem.NewService([]string{allowed}),
			hostPath:   outside,
			accessibly: false,
		},
		{
			name:       "mount parent of granted subdirectory",
			fsService:  filesystem.NewService([]string{sub}),
			hostPath:   allowed,
			accessibly: false,
		},
		{
			name:       "mount equals allowed root",
			fsService:  filesystem.NewService([]string{allowed}),
			hostPath:   allowed,
			accessibly: true,
		},
		{
			name:       "mount inside allowed root",
			fsService:  filesystem.NewService([]string{allowed}),
			hostPath:   sub,
			accessibly: true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
				effective.CRI.Volumes = []config.ShellVolume{
					{
						Name:     "work",
						HostPath: config.ShellHostPath{Path: tc.hostPath, Type: "Directory"},
					},
				}
				effective.CRI.VolumeMounts = []config.ShellVolumeMount{
					{Name: "work", MountPath: "/work"},
				}
			})
			criFake := &serviceTestCRI{
				discovery: criDiscovery{Status: criStatusRunning},
			}
			service := serviceTestService(effective, criFake, criFake, tc.fsService)

			output, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
			require.NoError(t, err)
			var document shellInfoTestDocument
			require.NoError(t, json.Unmarshal([]byte(output), &document))
			require.Len(t, document.Mounts, 1)
			assert.Equal(t, tc.accessibly, document.Mounts[0].FilesystemAccessible)
			assert.Equal(t, int64(1), criFake.discoverCalls.Load())
		})
	}

	t.Run("DirectoryOrCreate mount is not provisioned", func(t *testing.T) {
		createdPath := filepath.Join(allowed, "will-not-create")
		effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.Volumes = []config.ShellVolume{
				{
					Name:     "created",
					HostPath: config.ShellHostPath{Path: createdPath, Type: "DirectoryOrCreate"},
				},
			}
			effective.CRI.VolumeMounts = []config.ShellVolumeMount{
				{Name: "created", MountPath: "/created"},
			}
		})
		criFake := &serviceTestCRI{discovery: criDiscovery{Status: criStatusRunning}}
		service := serviceTestService(
			effective,
			criFake,
			criFake,
			filesystem.NewService([]string{allowed}),
		)

		output, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
		require.NoError(t, err)
		var document shellInfoTestDocument
		require.NoError(t, json.Unmarshal([]byte(output), &document))
		require.Len(t, document.Mounts, 1)
		assert.True(t, document.Mounts[0].FilesystemAccessible)

		_, statErr := os.Stat(createdPath)
		assert.True(t, os.IsNotExist(statErr), "shell_info must never create DirectoryOrCreate host paths")
	})
}

func TestShellInfoCRIMissingIdentityValidationAndNoMounts(t *testing.T) {
	t.Run("missing identity without bot id reports unavailable", func(t *testing.T) {
		effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.InstanceName = ""
			effective.CRI.RuntimeEndpoint = fmt.Sprintf(
				"unix://%s",
				filepath.Join(t.TempDir(), "missing.sock"),
			)
		})
		service, err := NewService(ServiceOptions{Config: shellTestSnapshot(effective), BotID: 0})
		require.NoError(t, err)
		t.Cleanup(func() { _ = service.Close() })

		output, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
		require.NoError(t, err)
		var document shellInfoTestDocument
		require.NoError(t, json.Unmarshal([]byte(output), &document))
		assert.Equal(t, "unavailable", document.ContainerStatus)
		assert.False(t, document.RecreationPending)
		assert.NotContains(t, output, "bot-0")
	})

	t.Run("malformed arguments rejected before Discover", func(t *testing.T) {
		criFake := &serviceTestCRI{discovery: criDiscovery{Status: criStatusRunning}}
		service := serviceTestService(serviceTestCRIEffective(t, nil), criFake, criFake, nil)
		for _, input := range []string{"", "not-json", "[]", `{"x":1}`} {
			_, err := service.ShellInfo(t.Context(), input)
			require.Error(t, err)
			assert.Zero(t, criFake.discoverCalls.Load())
		}
	})

	t.Run("empty mounts serializes as an array", func(t *testing.T) {
		criFake := &serviceTestCRI{discovery: criDiscovery{Status: criStatusRunning}}
		service := serviceTestService(serviceTestCRIEffective(t, nil), criFake, criFake, nil)
		output, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
		require.NoError(t, err)
		assert.Contains(t, output, `"mounts":[]`)
	})

	t.Run("unavailable discovery error is not returned or logged with endpoint", func(t *testing.T) {
		logs := criLifecycleTestCaptureLogs(t)
		const sentinel = "endpoint-sentinel-no-log"
		effective := serviceTestCRIEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.RuntimeEndpoint = fmt.Sprintf("unix:///tmp/%s.sock", sentinel)
		})
		criFake := &serviceTestCRI{
			discovery: criDiscovery{
				Status:            criStatusUnavailable,
				RecreationPending: false,
				Err:               fmt.Errorf("CRI connect/discovery failed: %s", sentinel),
			},
		}
		service := serviceTestService(effective, criFake, criFake, nil)

		output, err := service.ShellInfo(t.Context(), `{"environment":"default"}`)
		require.NoError(t, err)
		assert.Contains(t, output, `"container_status":"unavailable"`)
		assert.Contains(t, output, `"recreation_pending":false`)
		assert.NotContains(t, output, sentinel)
		for _, entry := range logs.All() {
			text := fmt.Sprintf("%s %v", entry.Message, entry.ContextMap())
			assert.NotContains(t, text, sentinel)
		}
	})
}
