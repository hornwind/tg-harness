package config

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/spf13/viper"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func shellStringPtrForTest(value string) *string {
	return new(value)
}

func shellInt64PtrForTest(value int64) *int64 {
	return new(value)
}

func shellStringSlicePtrForTest(values ...string) *[]string {
	slice := append([]string{}, values...)
	return &slice
}

func enabledShellCRIForTest() ShellConfig {
	cfg := DefaultShellConfig()
	cfg.Enabled = true
	cfg.Runtime = "cri"
	cfg.CRI.Image = "python:3.13-slim"
	return cfg
}

func enabledShellHostForTest() ShellConfig {
	cfg := DefaultShellConfig()
	cfg.Enabled = true
	cfg.Runtime = "host"
	return cfg
}

func fullyInvalidShellConfigForTest() ShellConfig {
	cfg := DefaultShellConfig()
	cfg.Enabled = false
	cfg.Runtime = "bogus"
	cfg.Shell = "fish"
	cfg.Timeout = "not-a-duration"
	cfg.MaxOutputBytes = -1
	cfg.Host.InheritEnv = shellStringSlicePtrForTest("A=B", "A=B", "")
	cfg.Host.Env = []ShellEnvVar{{Name: "BAD=NAME", Value: "bad\x00value"}}
	cfg.Host.WorkingDir = "/tmp/\x00bad"
	cfg.CRI.RuntimeEndpoint = "http:///not-a-socket"
	cfg.CRI.InstanceName = "invalid/name"
	cfg.CRI.Lifetime = "-1s"
	cfg.CRI.ConflictPolicy = "Ignore"
	cfg.CRI.Image = ""
	cfg.CRI.ImagePullPolicy = "Sometimes"
	cfg.CRI.Command = []string{"\x00"}
	cfg.CRI.Args = []string{"\x00"}
	cfg.CRI.WorkingDir = "relative\x00"
	cfg.CRI.Env = []ShellEnvVar{{Name: "DUP", Value: "1"}, {Name: "DUP", Value: "2"}}
	cfg.CRI.Resources.Limits.CPU = shellStringPtrForTest("bad")
	cfg.CRI.Resources.Limits.Memory = shellStringPtrForTest("bad")
	cfg.CRI.SecurityContext.RunAsUser = shellInt64PtrForTest(-1)
	cfg.CRI.SecurityContext.RunAsGroup = shellInt64PtrForTest(-2)
	cfg.CRI.SecurityContext.Capabilities.Drop = shellStringSlicePtrForTest("")
	cfg.CRI.Volumes = []ShellVolume{{Name: "", HostPath: ShellHostPath{Path: "relative", Type: "Bad"}}}
	cfg.CRI.VolumeMounts = []ShellVolumeMount{{Name: "missing", MountPath: "relative"}}
	return cfg
}

type shellValidationCase struct {
	name    string
	mutate  func(*ShellConfig)
	wantErr string
}

func runShellValidationCases(t *testing.T, base func() ShellConfig, cases []shellValidationCase) {
	t.Helper()
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			cfg := base()
			if tt.mutate != nil {
				tt.mutate(&cfg)
			}
			err := cfg.validate()
			if tt.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.wantErr)
		})
	}
}

func TestShellConfig_Defaults(t *testing.T) {
	cfg, err := loadWorkerYAMLErr(t, "tg_token: token\n")
	require.NoError(t, err)
	assert.Equal(t, DefaultShellConfig(), cfg.Shell)
	assert.Equal(t, DefaultShellConfig(), defaultConfig.Shell)

	effective, err := cfg.Shell.Effective()
	require.NoError(t, err)
	assert.Equal(t, "host", effective.Runtime)
	assert.Equal(t, "bash", effective.Shell)
	assert.Equal(t, 60*time.Second, effective.Timeout)
	assert.Equal(t, "60s", effective.TimeoutText)
	assert.Equal(t, 32768, effective.MaxOutputBytes)
	assert.Equal(t, []string{"PATH", "HOME", "LANG", "USER", "TZ"}, effective.Host.InheritEnv)
	assert.NotNil(t, effective.Host.Env)
	assert.Empty(t, effective.Host.Env)
	assert.Empty(t, effective.Host.WorkingDir)

	cfg.Shell.Runtime = "cri"
	effective, err = cfg.Shell.Effective()
	require.NoError(t, err)
	assert.Equal(t, "unix:///run/cri-dockerd.sock", effective.CRI.RuntimeEndpoint)
	assert.Empty(t, effective.CRI.InstanceName)
	assert.Equal(t, time.Duration(0), effective.CRI.Lifetime)
	assert.Equal(t, "0", effective.CRI.LifetimeText)
	assert.Equal(t, "Error", effective.CRI.ConflictPolicy)
	assert.Empty(t, effective.CRI.Image)
	assert.Equal(t, "IfNotPresent", effective.CRI.ImagePullPolicy)
	assert.NotNil(t, effective.CRI.Command)
	assert.Empty(t, effective.CRI.Command)
	assert.NotNil(t, effective.CRI.Args)
	assert.Empty(t, effective.CRI.Args)
	assert.Empty(t, effective.CRI.WorkingDir)
	assert.NotNil(t, effective.CRI.Env)
	assert.Empty(t, effective.CRI.Env)
	assert.Equal(t, int64(1000), effective.CRI.CPULimitMillis)
	assert.Equal(t, int64(1073741824), effective.CRI.MemoryLimitBytes)
	assert.Nil(t, effective.CRI.RunAsUser)
	assert.Nil(t, effective.CRI.RunAsGroup)
	assert.False(t, effective.CRI.AllowPrivilegeEscalation)
	assert.False(t, effective.CRI.ReadOnlyRootFilesystem)
	assert.Equal(t, []string{"ALL"}, effective.CRI.DropCapabilities)
	assert.Equal(t, ShellSeccompProfile{Type: "RuntimeDefault"}, effective.CRI.SeccompProfile)
	assert.Empty(t, effective.CRI.EmptyDirRoot)
	assert.NotNil(t, effective.CRI.Volumes)
	assert.Empty(t, effective.CRI.Volumes)
	assert.NotNil(t, effective.CRI.VolumeMounts)
	assert.Empty(t, effective.CRI.VolumeMounts)
}

func TestShellConfig_EnabledWithoutRuntimeUsesHost(t *testing.T) {
	cfg, err := loadWorkerYAMLErr(t, "tg_token: token\nshell:\n  enabled: true\n")
	require.NoError(t, err)
	require.NoError(t, cfg.validate())
	require.True(t, cfg.Shell.Enabled)
	assert.Equal(t, "host", cfg.Shell.Runtime)
}

func TestShellConfig_FullDefaultsRoundTrip(t *testing.T) {
	const yamlStr = `tg_token: token
shell:
  enabled: false
  runtime: host
  shell: bash
  timeout: "60s"
  max_output_bytes: 32768
  host:
    inheritEnv: [PATH, HOME, LANG, USER, TZ]
    env: []
    workingDir: ""
  cri:
    runtimeEndpoint: "unix:///run/cri-dockerd.sock"
    instanceName: ""
    lifetime: "0"
    conflictPolicy: Error
    image: ""
    imagePullPolicy: IfNotPresent
    command: []
    args: []
    workingDir: ""
    env: []
    resources:
      limits:
        cpu: "1000m"
        memory: "1Gi"
    securityContext:
      allowPrivilegeEscalation: false
      readOnlyRootFilesystem: false
      capabilities:
        drop: ["ALL"]
    volumes: []
    volumeMounts: []
`
	cfg, err := loadWorkerYAMLErr(t, yamlStr)
	require.NoError(t, err)
	assert.Equal(t, DefaultShellConfig(), cfg.Shell)
}

func TestShellConfig_CombinedExample(t *testing.T) {
	const yamlStr = `tg_token: token
shell:
  enabled: true
  runtime: cri
  shell: bash
  timeout: "60s"
  max_output_bytes: 32768
  cri:
    runtimeEndpoint: "unix:///run/cri-dockerd.sock"
    instanceName: my-personal-bot
    lifetime: "24h"
    conflictPolicy: Error
    image: python:3.13-slim
    imagePullPolicy: IfNotPresent
    command: ["sleep"]
    args: ["infinity"]
    workingDir: /workspace
    env:
      - name: PYTHONUNBUFFERED
        value: "1"
    resources:
      limits:
        cpu: "1000m"
        memory: "1Gi"
    securityContext:
      runAsUser: 1000
      runAsGroup: 1000
      allowPrivilegeEscalation: false
      readOnlyRootFilesystem: false
      capabilities:
        drop: ["ALL"]
    volumes:
      - name: workspace
        hostPath:
          path: /home/bot/projects
          type: Directory
    volumeMounts:
      - name: workspace
        mountPath: /workspace
        readOnly: false
`
	cfg, err := loadWorkerYAMLErr(t, yamlStr)
	require.NoError(t, err)
	require.NoError(t, cfg.validate())

	shell := cfg.Shell
	assert.True(t, shell.Enabled)
	assert.Equal(t, "cri", shell.Runtime)
	assert.Equal(t, "bash", shell.Shell)
	assert.Equal(t, "60s", shell.Timeout)
	assert.Equal(t, 32768, shell.MaxOutputBytes)

	cri := shell.CRI
	assert.Equal(t, "unix:///run/cri-dockerd.sock", cri.RuntimeEndpoint)
	assert.Equal(t, "my-personal-bot", cri.InstanceName)
	assert.Equal(t, "24h", cri.Lifetime)
	assert.Equal(t, "Error", cri.ConflictPolicy)
	assert.Equal(t, "python:3.13-slim", cri.Image)
	assert.Equal(t, "IfNotPresent", cri.ImagePullPolicy)
	assert.Equal(t, []string{"sleep"}, cri.Command)
	assert.Equal(t, []string{"infinity"}, cri.Args)
	assert.Equal(t, "/workspace", cri.WorkingDir)
	assert.Equal(t, []ShellEnvVar{{Name: "PYTHONUNBUFFERED", Value: "1"}}, cri.Env)
	require.NotNil(t, cri.Resources.Limits.CPU)
	assert.Equal(t, "1000m", *cri.Resources.Limits.CPU)
	require.NotNil(t, cri.Resources.Limits.Memory)
	assert.Equal(t, "1Gi", *cri.Resources.Limits.Memory)
	require.NotNil(t, cri.SecurityContext.RunAsUser)
	assert.Equal(t, int64(1000), *cri.SecurityContext.RunAsUser)
	require.NotNil(t, cri.SecurityContext.RunAsGroup)
	assert.Equal(t, int64(1000), *cri.SecurityContext.RunAsGroup)
	assert.False(t, cri.SecurityContext.AllowPrivilegeEscalation)
	assert.False(t, cri.SecurityContext.ReadOnlyRootFilesystem)
	require.NotNil(t, cri.SecurityContext.Capabilities.Drop)
	assert.Equal(t, []string{"ALL"}, *cri.SecurityContext.Capabilities.Drop)
	assert.Equal(t, []ShellVolume{{
		Name:     "workspace",
		HostPath: ShellHostPath{Path: "/home/bot/projects", Type: "Directory"},
	}}, cri.Volumes)
	assert.Equal(t, []ShellVolumeMount{{
		Name:      "workspace",
		MountPath: "/workspace",
		ReadOnly:  false,
	}}, cri.VolumeMounts)

	effective, err := shell.Effective()
	require.NoError(t, err)
	assert.Equal(t, "cri", effective.Runtime)
	assert.Equal(t, "bash", effective.Shell)
	assert.Equal(t, 60*time.Second, effective.Timeout)
	assert.Equal(t, "60s", effective.TimeoutText)
	assert.Equal(t, 32768, effective.MaxOutputBytes)
	assert.Equal(t, "unix:///run/cri-dockerd.sock", effective.CRI.RuntimeEndpoint)
	assert.Equal(t, "my-personal-bot", effective.CRI.InstanceName)
	assert.Equal(t, 24*time.Hour, effective.CRI.Lifetime)
	assert.Equal(t, "24h", effective.CRI.LifetimeText)
	assert.Equal(t, "Error", effective.CRI.ConflictPolicy)
	assert.Equal(t, "python:3.13-slim", effective.CRI.Image)
	assert.Equal(t, "IfNotPresent", effective.CRI.ImagePullPolicy)
	assert.Equal(t, []string{"sleep"}, effective.CRI.Command)
	assert.Equal(t, []string{"infinity"}, effective.CRI.Args)
	assert.Equal(t, "/workspace", effective.CRI.WorkingDir)
	assert.Equal(t, []ShellEnvVar{{Name: "PYTHONUNBUFFERED", Value: "1"}}, effective.CRI.Env)
	assert.Equal(t, int64(1000), effective.CRI.CPULimitMillis)
	assert.Equal(t, int64(1073741824), effective.CRI.MemoryLimitBytes)
	require.NotNil(t, effective.CRI.RunAsUser)
	assert.Equal(t, int64(1000), *effective.CRI.RunAsUser)
	require.NotNil(t, effective.CRI.RunAsGroup)
	assert.Equal(t, int64(1000), *effective.CRI.RunAsGroup)
	assert.False(t, effective.CRI.AllowPrivilegeEscalation)
	assert.False(t, effective.CRI.ReadOnlyRootFilesystem)
	assert.Equal(t, []string{"ALL"}, effective.CRI.DropCapabilities)
	assert.Equal(t, []ShellVolume{{
		Name:     "workspace",
		HostPath: ShellHostPath{Path: "/home/bot/projects", Type: "Directory"},
	}}, effective.CRI.Volumes)
	assert.Equal(t, []ShellVolumeMount{{
		Name:      "workspace",
		MountPath: "/workspace",
		ReadOnly:  false,
	}}, effective.CRI.VolumeMounts)
}

func TestShellConfig_GetterReflectsRootField(t *testing.T) {
	cfg := &Config{Shell: DefaultShellConfig()}
	getter := cfg.GetShellConfig()
	assert.Same(t, &cfg.Shell, getter)

	cfg.Shell = enabledShellCRIForTest()
	assert.True(t, getter.Enabled)
	assert.Equal(t, "python:3.13-slim", getter.CRI.Image)
}

func TestShellConfig_PresenceDecodeProbe(t *testing.T) {
	load := func(t *testing.T, yamlStr string) ShellConfig {
		t.Helper()
		cfg, err := loadWorkerYAMLErr(t, yamlStr)
		require.NoError(t, err)
		require.NoError(t, cfg.Shell.validate())
		return cfg.Shell
	}

	t.Run("omitted limits use defaults", func(t *testing.T) {
		shell := load(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
`)
		effective, err := shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, int64(1000), effective.CRI.CPULimitMillis)
		assert.Equal(t, int64(1073741824), effective.CRI.MemoryLimitBytes)
	})

	t.Run("explicit zero limits disable limits", func(t *testing.T) {
		shell := load(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    resources:
      limits:
        cpu: "0"
        memory: "0"
`)
		require.NotNil(t, shell.CRI.Resources.Limits.CPU)
		assert.Equal(t, "0", *shell.CRI.Resources.Limits.CPU)
		require.NotNil(t, shell.CRI.Resources.Limits.Memory)
		assert.Equal(t, "0", *shell.CRI.Resources.Limits.Memory)
		effective, err := shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, int64(0), effective.CRI.CPULimitMillis)
		assert.Equal(t, int64(0), effective.CRI.MemoryLimitBytes)
	})

	t.Run("omitted capabilities drop uses default", func(t *testing.T) {
		shell := load(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
`)
		effective, err := shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, []string{"ALL"}, effective.CRI.DropCapabilities)
	})

	t.Run("explicit empty capabilities drop drops nothing", func(t *testing.T) {
		shell := load(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      capabilities:
        drop: []
`)
		require.NotNil(t, shell.CRI.SecurityContext.Capabilities.Drop)
		assert.Empty(t, *shell.CRI.SecurityContext.Capabilities.Drop)
		effective, err := shell.Effective()
		require.NoError(t, err)
		assert.NotNil(t, effective.CRI.DropCapabilities)
		assert.Empty(t, effective.CRI.DropCapabilities)
	})

	t.Run("omitted inheritEnv uses default", func(t *testing.T) {
		shell := load(t, `tg_token: token
shell:
  enabled: true
  runtime: host
`)
		effective, err := shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, []string{"PATH", "HOME", "LANG", "USER", "TZ"}, effective.Host.InheritEnv)
	})

	t.Run("explicit empty inheritEnv inherits nothing", func(t *testing.T) {
		shell := load(t, `tg_token: token
shell:
  enabled: true
  runtime: host
  host:
    inheritEnv: []
`)
		require.NotNil(t, shell.Host.InheritEnv)
		assert.Empty(t, *shell.Host.InheritEnv)
		effective, err := shell.Effective()
		require.NoError(t, err)
		assert.NotNil(t, effective.Host.InheritEnv)
		assert.Empty(t, effective.Host.InheritEnv)
	})

	t.Run("omitted resources subtree applies defaults", func(t *testing.T) {
		shell := load(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    resources: {}
`)
		effective, err := shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, int64(1000), effective.CRI.CPULimitMillis)
		assert.Equal(t, int64(1073741824), effective.CRI.MemoryLimitBytes)
	})

	t.Run("omitted limits subtree applies defaults", func(t *testing.T) {
		shell := load(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    resources:
      limits: {}
`)
		effective, err := shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, int64(1000), effective.CRI.CPULimitMillis)
		assert.Equal(t, int64(1073741824), effective.CRI.MemoryLimitBytes)
	})

	t.Run("omitted securityContext subtree applies defaults", func(t *testing.T) {
		shell := load(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext: {}
`)
		effective, err := shell.Effective()
		require.NoError(t, err)
		assert.Nil(t, effective.CRI.RunAsUser)
		assert.Nil(t, effective.CRI.RunAsGroup)
		assert.False(t, effective.CRI.AllowPrivilegeEscalation)
		assert.False(t, effective.CRI.ReadOnlyRootFilesystem)
		assert.Equal(t, []string{"ALL"}, effective.CRI.DropCapabilities)
	})

	t.Run("omitted capabilities subtree applies defaults", func(t *testing.T) {
		shell := load(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      allowPrivilegeEscalation: true
`)
		effective, err := shell.Effective()
		require.NoError(t, err)
		assert.True(t, effective.CRI.AllowPrivilegeEscalation)
		assert.Equal(t, []string{"ALL"}, effective.CRI.DropCapabilities)
	})
}

func TestShellConfig_EmptyEnvValueAndOverride(t *testing.T) {
	t.Run("host empty value preserved and static override allowed", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  runtime: host
  host:
    inheritEnv: [PATH]
    env:
      - name: PATH
        value: /custom/bin
      - name: EMPTY_VALUE
        value: ""
`)
		require.NoError(t, err)
		require.NoError(t, cfg.Shell.validate())

		want := []ShellEnvVar{
			{Name: "PATH", Value: "/custom/bin"},
			{Name: "EMPTY_VALUE", Value: ""},
		}
		assert.Equal(t, want, cfg.Shell.Host.Env)
		effective, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, []string{"PATH"}, effective.Host.InheritEnv)
		assert.Equal(t, want, effective.Host.Env)
	})

	t.Run("cri empty value preserved", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    env:
      - name: EMPTY_VALUE
        value: ""
`)
		require.NoError(t, err)
		require.NoError(t, cfg.Shell.validate())

		want := []ShellEnvVar{{Name: "EMPTY_VALUE", Value: ""}}
		assert.Equal(t, want, cfg.Shell.CRI.Env)
		effective, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, want, effective.CRI.Env)
	})
}

func TestShellConfig_WorkingDirectories(t *testing.T) {
	t.Run("host relative workingDir accepted", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  runtime: host
  host:
    workingDir: scripts/work
`)
		require.NoError(t, err)
		require.NoError(t, cfg.validate())
		assert.Equal(t, "scripts/work", cfg.Shell.Host.WorkingDir)
		effective, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, "scripts/work", effective.Host.WorkingDir)
	})

	t.Run("cri absolute workingDir accepted", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    workingDir: /workspace
`)
		require.NoError(t, err)
		require.NoError(t, cfg.validate())
		assert.Equal(t, "/workspace", cfg.Shell.CRI.WorkingDir)
		effective, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, "/workspace", effective.CRI.WorkingDir)
	})
}

func TestShellConfig_MountPathSemantics(t *testing.T) {
	t.Run("nested and overlapping paths accepted without normalization", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    volumes:
      - name: workspace
        hostPath:
          path: /srv/data
          type: Directory
    volumeMounts:
      - name: workspace
        mountPath: /workspace
      - name: workspace
        mountPath: /workspace/nested
      - name: workspace
        mountPath: /workspace/../other
`)
		require.NoError(t, err)
		require.NoError(t, cfg.Shell.validate())

		want := []ShellVolumeMount{
			{Name: "workspace", MountPath: "/workspace", ReadOnly: false},
			{Name: "workspace", MountPath: "/workspace/nested", ReadOnly: false},
			{Name: "workspace", MountPath: "/workspace/../other", ReadOnly: false},
		}
		assert.Equal(t, want, cfg.Shell.CRI.VolumeMounts)
		effective, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, want, effective.CRI.VolumeMounts)
	})

	t.Run("duplicate mount paths rejected", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    volumes:
      - name: data
        hostPath:
          path: /srv/data
          type: Directory
    volumeMounts:
      - name: data
        mountPath: /data
      - name: data
        mountPath: /data
`)
		require.NoError(t, err)
		err = cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.cri.volumeMounts[1].mountPath")
	})
}

func TestShellConfig_CommonValidation(t *testing.T) {
	cases := []shellValidationCase{
		{name: "default cri config valid"},
		{name: "host runtime valid", mutate: func(c *ShellConfig) { c.Runtime = "host" }},
		{name: "sh shell valid", mutate: func(c *ShellConfig) { c.Shell = "sh" }},
		{name: "zsh shell valid", mutate: func(c *ShellConfig) { c.Shell = "zsh" }},
		{name: "timeout 1m valid", mutate: func(c *ShellConfig) { c.Timeout = "1m" }},
		{name: "timeout 500ms valid", mutate: func(c *ShellConfig) { c.Timeout = "500ms" }},
		{name: "max output one valid", mutate: func(c *ShellConfig) { c.MaxOutputBytes = 1 }},
		{
			name:    "invalid runtime",
			mutate:  func(c *ShellConfig) { c.Runtime = "container" },
			wantErr: "shell.runtime",
		},
		{
			name:    "invalid shell",
			mutate:  func(c *ShellConfig) { c.Shell = "fish" },
			wantErr: "shell.shell",
		},
		{
			name:    "empty timeout",
			mutate:  func(c *ShellConfig) { c.Timeout = "" },
			wantErr: "shell.timeout",
		},
		{
			name:    "malformed timeout",
			mutate:  func(c *ShellConfig) { c.Timeout = "soon" },
			wantErr: "shell.timeout",
		},
		{
			name:    "zero timeout",
			mutate:  func(c *ShellConfig) { c.Timeout = "0s" },
			wantErr: "shell.timeout",
		},
		{
			name:    "negative timeout",
			mutate:  func(c *ShellConfig) { c.Timeout = "-1s" },
			wantErr: "shell.timeout",
		},
		{
			name:    "zero max output",
			mutate:  func(c *ShellConfig) { c.MaxOutputBytes = 0 },
			wantErr: "shell.max_output_bytes",
		},
		{
			name:    "negative max output",
			mutate:  func(c *ShellConfig) { c.MaxOutputBytes = -5 },
			wantErr: "shell.max_output_bytes",
		},
	}
	runShellValidationCases(t, enabledShellCRIForTest, cases)
}

func TestShellConfig_HostValidation(t *testing.T) {
	cases := []shellValidationCase{
		{name: "default host config valid"},
		{name: "relative workingDir valid", mutate: func(c *ShellConfig) { c.Host.WorkingDir = "scripts/run" }},
		{name: "absolute workingDir valid", mutate: func(c *ShellConfig) { c.Host.WorkingDir = "/tmp/work" }},
		{name: "empty workingDir valid", mutate: func(c *ShellConfig) { c.Host.WorkingDir = "" }},
		{
			name:   "explicit empty inheritEnv valid",
			mutate: func(c *ShellConfig) { c.Host.InheritEnv = shellStringSlicePtrForTest() },
		},
		{
			name:   "nil inheritEnv valid",
			mutate: func(c *ShellConfig) { c.Host.InheritEnv = nil },
		},
		{
			name: "static env may override inherited name",
			mutate: func(c *ShellConfig) {
				c.Host.InheritEnv = shellStringSlicePtrForTest("PATH")
				c.Host.Env = []ShellEnvVar{{Name: "PATH", Value: "/custom/bin"}}
			},
		},
		{
			name:   "env value may contain equals",
			mutate: func(c *ShellConfig) { c.Host.Env = []ShellEnvVar{{Name: "A", Value: "x=y"}} },
		},
		{
			name: "inheritEnv empty entry rejected",
			mutate: func(c *ShellConfig) {
				c.Host.InheritEnv = shellStringSlicePtrForTest("PATH", "")
			},
			wantErr: "shell.host.inheritEnv[1]",
		},
		{
			name: "inheritEnv equals rejected",
			mutate: func(c *ShellConfig) {
				c.Host.InheritEnv = shellStringSlicePtrForTest("A=B")
			},
			wantErr: "shell.host.inheritEnv[0]",
		},
		{
			name: "inheritEnv NUL rejected",
			mutate: func(c *ShellConfig) {
				c.Host.InheritEnv = shellStringSlicePtrForTest("A\x00B")
			},
			wantErr: "shell.host.inheritEnv[0]",
		},
		{
			name: "inheritEnv duplicate rejected",
			mutate: func(c *ShellConfig) {
				c.Host.InheritEnv = shellStringSlicePtrForTest("PATH", "PATH")
			},
			wantErr: "shell.host.inheritEnv[1]",
		},
		{
			name: "env empty name rejected",
			mutate: func(c *ShellConfig) {
				c.Host.Env = []ShellEnvVar{{Name: "", Value: "v"}}
			},
			wantErr: "shell.host.env[0].name",
		},
		{
			name: "env equals name rejected",
			mutate: func(c *ShellConfig) {
				c.Host.Env = []ShellEnvVar{{Name: "A=B", Value: "v"}}
			},
			wantErr: "shell.host.env[0].name",
		},
		{
			name: "env NUL name rejected",
			mutate: func(c *ShellConfig) {
				c.Host.Env = []ShellEnvVar{{Name: "A\x00B", Value: "v"}}
			},
			wantErr: "shell.host.env[0].name",
		},
		{
			name: "env NUL value rejected",
			mutate: func(c *ShellConfig) {
				c.Host.Env = []ShellEnvVar{{Name: "A", Value: "v\x00"}}
			},
			wantErr: "shell.host.env[0].value",
		},
		{
			name: "env duplicate names rejected",
			mutate: func(c *ShellConfig) {
				c.Host.Env = []ShellEnvVar{
					{Name: "A", Value: "1"},
					{Name: "A", Value: "2"},
				}
			},
			wantErr: "shell.host.env[1].name",
		},
		{
			name:    "workingDir NUL rejected",
			mutate:  func(c *ShellConfig) { c.Host.WorkingDir = "/tmp/\x00work" },
			wantErr: "shell.host.workingDir",
		},
	}
	runShellValidationCases(t, enabledShellHostForTest, cases)
}

func TestShellConfig_CRIValidation(t *testing.T) {
	cases := []shellValidationCase{
		{name: "default cri config valid"},
		{name: "custom unix endpoint valid", mutate: func(c *ShellConfig) {
			c.CRI.RuntimeEndpoint = "unix:///tmp/cri.sock"
		}},
		{name: "recreate conflict policy valid", mutate: func(c *ShellConfig) {
			c.CRI.ConflictPolicy = "Recreate"
		}},
		{name: "always pull policy valid", mutate: func(c *ShellConfig) {
			c.CRI.ImagePullPolicy = "Always"
		}},
		{name: "never pull policy valid", mutate: func(c *ShellConfig) {
			c.CRI.ImagePullPolicy = "Never"
		}},
		{name: "unsupported scheme rejected", mutate: func(c *ShellConfig) {
			c.CRI.RuntimeEndpoint = "http:///run/cri.sock"
		}, wantErr: "shell.cri.runtimeEndpoint"},
		{name: "missing double slash rejected", mutate: func(c *ShellConfig) {
			c.CRI.RuntimeEndpoint = "unix:/run/cri.sock"
		}, wantErr: "shell.cri.runtimeEndpoint"},
		{name: "relative endpoint path rejected", mutate: func(c *ShellConfig) {
			c.CRI.RuntimeEndpoint = "unix://run/cri.sock"
		}, wantErr: "shell.cri.runtimeEndpoint"},
		{name: "non-empty endpoint host rejected", mutate: func(c *ShellConfig) {
			c.CRI.RuntimeEndpoint = "unix://localhost/run/cri.sock"
		}, wantErr: "shell.cri.runtimeEndpoint"},
		{name: "endpoint query rejected", mutate: func(c *ShellConfig) {
			c.CRI.RuntimeEndpoint = "unix:///run/cri.sock?x=1"
		}, wantErr: "shell.cri.runtimeEndpoint"},
		{name: "endpoint fragment rejected", mutate: func(c *ShellConfig) {
			c.CRI.RuntimeEndpoint = "unix:///run/cri.sock#frag"
		}, wantErr: "shell.cri.runtimeEndpoint"},
		{name: "endpoint userinfo rejected", mutate: func(c *ShellConfig) {
			c.CRI.RuntimeEndpoint = "unix://user@/run/cri.sock"
		}, wantErr: "shell.cri.runtimeEndpoint"},
		{name: "endpoint parse error rejected", mutate: func(c *ShellConfig) {
			c.CRI.RuntimeEndpoint = "unix:///%zz"
		}, wantErr: "shell.cri.runtimeEndpoint"},
		{name: "endpoint encoded NUL rejected", mutate: func(c *ShellConfig) {
			c.CRI.RuntimeEndpoint = "unix:///run/%00cri.sock"
		}, wantErr: "shell.cri.runtimeEndpoint"},
		{name: "instanceName too long rejected", mutate: func(c *ShellConfig) {
			c.CRI.InstanceName = strings.Repeat("a", 64)
		}, wantErr: "shell.cri.instanceName"},
		{name: "instanceName invalid char rejected", mutate: func(c *ShellConfig) {
			c.CRI.InstanceName = "bad/name"
		}, wantErr: "shell.cri.instanceName"},
		{name: "instanceName leading dash rejected", mutate: func(c *ShellConfig) {
			c.CRI.InstanceName = "-bot"
		}, wantErr: "shell.cri.instanceName"},
		{name: "instanceName trailing dot rejected", mutate: func(c *ShellConfig) {
			c.CRI.InstanceName = "bot."
		}, wantErr: "shell.cri.instanceName"},
		{name: "instanceName space rejected", mutate: func(c *ShellConfig) {
			c.CRI.InstanceName = "bad name"
		}, wantErr: "shell.cri.instanceName"},
		{name: "lifetime malformed rejected", mutate: func(c *ShellConfig) {
			c.CRI.Lifetime = "not-a-duration"
		}, wantErr: "shell.cri.lifetime"},
		{name: "lifetime negative rejected", mutate: func(c *ShellConfig) {
			c.CRI.Lifetime = "-1s"
		}, wantErr: "shell.cri.lifetime"},
		{name: "conflict policy invalid rejected", mutate: func(c *ShellConfig) {
			c.CRI.ConflictPolicy = "Ignore"
		}, wantErr: "shell.cri.conflictPolicy"},
		{name: "empty image rejected", mutate: func(c *ShellConfig) {
			c.CRI.Image = ""
		}, wantErr: "shell.cri.image"},
		{name: "image NUL rejected", mutate: func(c *ShellConfig) {
			c.CRI.Image = "python\x00latest"
		}, wantErr: "shell.cri.image"},
		{name: "pull policy invalid rejected", mutate: func(c *ShellConfig) {
			c.CRI.ImagePullPolicy = "Sometimes"
		}, wantErr: "shell.cri.imagePullPolicy"},
		{name: "command NUL rejected", mutate: func(c *ShellConfig) {
			c.CRI.Command = []string{"sleep", "\x00"}
		}, wantErr: "shell.cri.command[1]"},
		{name: "args NUL rejected", mutate: func(c *ShellConfig) {
			c.CRI.Args = []string{"x\x00"}
		}, wantErr: "shell.cri.args[0]"},
		{name: "relative workingDir rejected", mutate: func(c *ShellConfig) {
			c.CRI.WorkingDir = "workspace"
		}, wantErr: "shell.cri.workingDir"},
		{name: "workingDir NUL rejected", mutate: func(c *ShellConfig) {
			c.CRI.WorkingDir = "/work\x00"
		}, wantErr: "shell.cri.workingDir"},
		{name: "cri env empty name rejected", mutate: func(c *ShellConfig) {
			c.CRI.Env = []ShellEnvVar{{Name: "", Value: "v"}}
		}, wantErr: "shell.cri.env[0].name"},
		{name: "cri env equals name rejected", mutate: func(c *ShellConfig) {
			c.CRI.Env = []ShellEnvVar{{Name: "A=B", Value: "v"}}
		}, wantErr: "shell.cri.env[0].name"},
		{name: "cri env NUL name rejected", mutate: func(c *ShellConfig) {
			c.CRI.Env = []ShellEnvVar{{Name: "A\x00B", Value: "v"}}
		}, wantErr: "shell.cri.env[0].name"},
		{name: "cri env NUL value rejected", mutate: func(c *ShellConfig) {
			c.CRI.Env = []ShellEnvVar{{Name: "A", Value: "v\x00"}}
		}, wantErr: "shell.cri.env[0].value"},
		{name: "cri env duplicate names rejected", mutate: func(c *ShellConfig) {
			c.CRI.Env = []ShellEnvVar{{Name: "A", Value: "1"}, {Name: "A", Value: "2"}}
		}, wantErr: "shell.cri.env[1].name"},
		{name: "cpu malformed rejected", mutate: func(c *ShellConfig) {
			c.CRI.Resources.Limits.CPU = shellStringPtrForTest("enough")
		}, wantErr: "shell.cri.resources.limits.cpu"},
		{name: "cpu negative rejected", mutate: func(c *ShellConfig) {
			c.CRI.Resources.Limits.CPU = shellStringPtrForTest("-1")
		}, wantErr: "shell.cri.resources.limits.cpu"},
		{name: "cpu below one milli rejected", mutate: func(c *ShellConfig) {
			c.CRI.Resources.Limits.CPU = shellStringPtrForTest("1u")
		}, wantErr: "shell.cri.resources.limits.cpu"},
		{name: "memory malformed rejected", mutate: func(c *ShellConfig) {
			c.CRI.Resources.Limits.Memory = shellStringPtrForTest("lots")
		}, wantErr: "shell.cri.resources.limits.memory"},
		{name: "memory negative rejected", mutate: func(c *ShellConfig) {
			c.CRI.Resources.Limits.Memory = shellStringPtrForTest("-1Mi")
		}, wantErr: "shell.cri.resources.limits.memory"},
		{name: "memory below one byte rejected", mutate: func(c *ShellConfig) {
			c.CRI.Resources.Limits.Memory = shellStringPtrForTest("1m")
		}, wantErr: "shell.cri.resources.limits.memory"},
		{name: "negative runAsUser rejected", mutate: func(c *ShellConfig) {
			c.CRI.SecurityContext.RunAsUser = shellInt64PtrForTest(-1)
		}, wantErr: "shell.cri.securityContext.runAsUser"},
		{name: "negative runAsGroup rejected", mutate: func(c *ShellConfig) {
			c.CRI.SecurityContext.RunAsUser = shellInt64PtrForTest(1000)
			c.CRI.SecurityContext.RunAsGroup = shellInt64PtrForTest(-1)
		}, wantErr: "shell.cri.securityContext.runAsGroup"},
		{name: "runAsGroup without runAsUser rejected", mutate: func(c *ShellConfig) {
			c.CRI.SecurityContext.RunAsGroup = shellInt64PtrForTest(1000)
		}, wantErr: "shell.cri.securityContext.runAsGroup"},
		{name: "empty capability drop rejected", mutate: func(c *ShellConfig) {
			c.CRI.SecurityContext.Capabilities.Drop = shellStringSlicePtrForTest("")
		}, wantErr: "shell.cri.securityContext.capabilities.drop[0]"},
		{name: "capability drop NUL rejected", mutate: func(c *ShellConfig) {
			c.CRI.SecurityContext.Capabilities.Drop = shellStringSlicePtrForTest("ALL\x00")
		}, wantErr: "shell.cri.securityContext.capabilities.drop[0]"},
		{name: "duplicate capability drop rejected", mutate: func(c *ShellConfig) {
			c.CRI.SecurityContext.Capabilities.Drop = shellStringSlicePtrForTest("ALL", "ALL")
		}, wantErr: "shell.cri.securityContext.capabilities.drop[1]"},
		{name: "volume empty name rejected", mutate: func(c *ShellConfig) {
			c.CRI.Volumes = []ShellVolume{{Name: "", HostPath: ShellHostPath{Path: "/data", Type: "Directory"}}}
		}, wantErr: "shell.cri.volumes[0].name"},
		{name: "volume NUL name rejected", mutate: func(c *ShellConfig) {
			c.CRI.Volumes = []ShellVolume{{
				Name:     "data\x00x",
				HostPath: ShellHostPath{Path: "/data", Type: "Directory"},
			}}
		}, wantErr: "shell.cri.volumes[0].name"},
		{name: "volume duplicate name rejected", mutate: func(c *ShellConfig) {
			c.CRI.Volumes = []ShellVolume{
				{Name: "data", HostPath: ShellHostPath{Path: "/data", Type: "Directory"}},
				{Name: "data", HostPath: ShellHostPath{Path: "/other", Type: "Directory"}},
			}
		}, wantErr: "shell.cri.volumes[1].name"},
		{name: "volume missing source rejected", mutate: func(c *ShellConfig) {
			c.CRI.Volumes = []ShellVolume{{Name: "data"}}
		}, wantErr: "shell.cri.volumes[0] must configure hostPath or emptyDir"},
		{name: "volume invalid hostPath type rejected", mutate: func(c *ShellConfig) {
			c.CRI.Volumes = []ShellVolume{{
				Name:     "data",
				HostPath: ShellHostPath{Path: "/data", Type: "File"},
			}}
		}, wantErr: "shell.cri.volumes[0].hostPath.type"},
		{name: "volume relative hostPath rejected", mutate: func(c *ShellConfig) {
			c.CRI.Volumes = []ShellVolume{{
				Name:     "data",
				HostPath: ShellHostPath{Path: "data", Type: "Directory"},
			}}
		}, wantErr: "shell.cri.volumes[0].hostPath.path"},
		{name: "volume hostPath NUL rejected", mutate: func(c *ShellConfig) {
			c.CRI.Volumes = []ShellVolume{{
				Name:     "data",
				HostPath: ShellHostPath{Path: "/data\x00x", Type: "Directory"},
			}}
		}, wantErr: "shell.cri.volumes[0].hostPath.path"},
		{name: "mount unknown volume rejected", mutate: func(c *ShellConfig) {
			c.CRI.Volumes = []ShellVolume{{
				Name:     "data",
				HostPath: ShellHostPath{Path: "/data", Type: "Directory"},
			}}
			c.CRI.VolumeMounts = []ShellVolumeMount{{Name: "missing", MountPath: "/mnt"}}
		}, wantErr: "shell.cri.volumeMounts[0].name"},
		{name: "mount relative mountPath rejected", mutate: func(c *ShellConfig) {
			c.CRI.Volumes = []ShellVolume{{
				Name:     "data",
				HostPath: ShellHostPath{Path: "/data", Type: "Directory"},
			}}
			c.CRI.VolumeMounts = []ShellVolumeMount{{Name: "data", MountPath: "mnt"}}
		}, wantErr: "shell.cri.volumeMounts[0].mountPath"},
		{name: "mount empty mountPath rejected", mutate: func(c *ShellConfig) {
			c.CRI.Volumes = []ShellVolume{{
				Name:     "data",
				HostPath: ShellHostPath{Path: "/data", Type: "Directory"},
			}}
			c.CRI.VolumeMounts = []ShellVolumeMount{{Name: "data", MountPath: ""}}
		}, wantErr: "shell.cri.volumeMounts[0].mountPath"},
		{name: "mount NUL mountPath rejected", mutate: func(c *ShellConfig) {
			c.CRI.Volumes = []ShellVolume{{
				Name:     "data",
				HostPath: ShellHostPath{Path: "/data", Type: "Directory"},
			}}
			c.CRI.VolumeMounts = []ShellVolumeMount{{Name: "data", MountPath: "/mnt\x00"}}
		}, wantErr: "shell.cri.volumeMounts[0].mountPath"},
		{name: "duplicate mountPath rejected", mutate: func(c *ShellConfig) {
			c.CRI.Volumes = []ShellVolume{{
				Name:     "data",
				HostPath: ShellHostPath{Path: "/data", Type: "Directory"},
			}}
			c.CRI.VolumeMounts = []ShellVolumeMount{
				{Name: "data", MountPath: "/mnt"},
				{Name: "data", MountPath: "/mnt"},
			}
		}, wantErr: "shell.cri.volumeMounts[1].mountPath"},
	}
	runShellValidationCases(t, enabledShellCRIForTest, cases)
}

func TestShellConfig_CRICommandArgsNULRejectHidesValue(t *testing.T) {
	const (
		commandSentinel = "command-SENTINEL-secret"
		argsSentinel    = "args-SENTINEL-secret"
	)
	cases := []struct {
		name     string
		mutate   func(*ShellConfig)
		key      string
		sentinel string
	}{
		{
			name: "command",
			mutate: func(c *ShellConfig) {
				c.CRI.Command = []string{"sleep", "command-SENTINEL-secret\x00tail"}
			},
			key:      "shell.cri.command[1]",
			sentinel: commandSentinel,
		},
		{
			name: "args",
			mutate: func(c *ShellConfig) {
				c.CRI.Args = []string{"args-SENTINEL-secret\x00tail", "ok"}
			},
			key:      "shell.cri.args[0]",
			sentinel: argsSentinel,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := enabledShellCRIForTest()
			tc.mutate(&cfg)
			err := cfg.validate()
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.key)
			assert.Contains(t, err.Error(), "must not contain NUL")
			assert.NotContains(t, err.Error(), tc.sentinel)
			assert.NotContains(t, err.Error(), "tail")
		})
	}
}

func TestShellConfig_CRIValidationPasses(t *testing.T) {
	t.Run("instanceName label values", func(t *testing.T) {
		values := []struct {
			name  string
			value string
		}{
			{name: "single letter", value: "a"},
			{name: "alphanumeric", value: "A1"},
			{name: "dashes", value: "bot-1"},
			{name: "dot and underscore", value: "my_bot.v1"},
			{name: "internal double dot", value: "a..b"},
			{name: "max length 63", value: strings.Repeat("a", 63)},
		}
		for _, tc := range values {
			t.Run(tc.name, func(t *testing.T) {
				cfg := enabledShellCRIForTest()
				cfg.CRI.InstanceName = tc.value
				require.NoError(t, cfg.validate())
			})
		}
	})

	t.Run("lifetime values", func(t *testing.T) {
		for _, value := range []string{"0", "0s", "24h", "1h30m"} {
			t.Run(value, func(t *testing.T) {
				cfg := enabledShellCRIForTest()
				cfg.CRI.Lifetime = value
				require.NoError(t, cfg.validate())
			})
		}
	})

	t.Run("cpu quantities", func(t *testing.T) {
		for _, value := range []string{"0", "0m", "1m", "1000m", "0.5", "2"} {
			t.Run(value, func(t *testing.T) {
				cfg := enabledShellCRIForTest()
				cfg.CRI.Resources.Limits.CPU = shellStringPtrForTest(value)
				require.NoError(t, cfg.validate())
			})
		}
	})

	t.Run("memory quantities", func(t *testing.T) {
		for _, value := range []string{"0", "1", "1Gi", "512Mi", "1M"} {
			t.Run(value, func(t *testing.T) {
				cfg := enabledShellCRIForTest()
				cfg.CRI.Resources.Limits.Memory = shellStringPtrForTest(value)
				require.NoError(t, cfg.validate())
			})
		}
	})

	t.Run("security context values", func(t *testing.T) {
		cases := []struct {
			name   string
			mutate func(*ShellConfig)
		}{
			{
				name: "explicit root user",
				mutate: func(c *ShellConfig) {
					c.CRI.SecurityContext.RunAsUser = shellInt64PtrForTest(0)
				},
			},
			{
				name: "explicit root user and group",
				mutate: func(c *ShellConfig) {
					c.CRI.SecurityContext.RunAsUser = shellInt64PtrForTest(0)
					c.CRI.SecurityContext.RunAsGroup = shellInt64PtrForTest(0)
				},
			},
			{
				name: "non-root user and group",
				mutate: func(c *ShellConfig) {
					c.CRI.SecurityContext.RunAsUser = shellInt64PtrForTest(1000)
					c.CRI.SecurityContext.RunAsGroup = shellInt64PtrForTest(1000)
				},
			},
			{
				name: "explicit security flags",
				mutate: func(c *ShellConfig) {
					c.CRI.SecurityContext.AllowPrivilegeEscalation = true
					c.CRI.SecurityContext.ReadOnlyRootFilesystem = true
				},
			},
			{
				name: "explicit empty capability drop",
				mutate: func(c *ShellConfig) {
					c.CRI.SecurityContext.Capabilities.Drop = shellStringSlicePtrForTest()
				},
			},
			{
				name: "custom capability drop",
				mutate: func(c *ShellConfig) {
					c.CRI.SecurityContext.Capabilities.Drop = shellStringSlicePtrForTest("ALL", "NET_RAW")
				},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				cfg := enabledShellCRIForTest()
				tc.mutate(&cfg)
				require.NoError(t, cfg.validate())
			})
		}
	})

	t.Run("volumes and mounts", func(t *testing.T) {
		cfg := enabledShellCRIForTest()
		cfg.CRI.Volumes = []ShellVolume{
			{Name: "data", HostPath: ShellHostPath{Path: "/srv/data", Type: "Directory"}},
			{Name: "unused", HostPath: ShellHostPath{Path: "/srv/unused", Type: "DirectoryOrCreate"}},
		}
		cfg.CRI.VolumeMounts = []ShellVolumeMount{
			{Name: "data", MountPath: "/data", ReadOnly: true},
		}
		require.NoError(t, cfg.validate())
	})

	t.Run("command and args values", func(t *testing.T) {
		cfg := enabledShellCRIForTest()
		cfg.CRI.Command = []string{"sleep"}
		cfg.CRI.Args = []string{"infinity"}
		cfg.CRI.WorkingDir = "/workspace"
		require.NoError(t, cfg.validate())
	})
}

func TestShellConfig_SelectedRuntimeOnlyValidation(t *testing.T) {
	t.Run("host runtime ignores malformed cri block", func(t *testing.T) {
		cfg := enabledShellHostForTest()
		cfg.CRI.RuntimeEndpoint = "http:///bad"
		cfg.CRI.InstanceName = "bad/name"
		cfg.CRI.Lifetime = "-1s"
		cfg.CRI.ConflictPolicy = "Ignore"
		cfg.CRI.Image = ""
		cfg.CRI.ImagePullPolicy = "Sometimes"
		cfg.CRI.Command = []string{"\x00"}
		cfg.CRI.Args = []string{"\x00"}
		cfg.CRI.WorkingDir = "relative"
		cfg.CRI.Env = []ShellEnvVar{{Name: "", Value: "v"}}
		cfg.CRI.Resources.Limits.CPU = shellStringPtrForTest("bad")
		cfg.CRI.Resources.Limits.Memory = shellStringPtrForTest("bad")
		cfg.CRI.SecurityContext.RunAsUser = shellInt64PtrForTest(-1)
		cfg.CRI.SecurityContext.RunAsGroup = shellInt64PtrForTest(-2)
		cfg.CRI.SecurityContext.Capabilities.Drop = shellStringSlicePtrForTest("")
		cfg.CRI.Volumes = []ShellVolume{{Name: "", HostPath: ShellHostPath{Path: "relative", Type: "Bad"}}}
		cfg.CRI.VolumeMounts = []ShellVolumeMount{{Name: "missing", MountPath: "relative"}}
		require.NoError(t, cfg.validate())
	})

	t.Run("cri runtime ignores malformed host block", func(t *testing.T) {
		cfg := enabledShellCRIForTest()
		cfg.Host.InheritEnv = shellStringSlicePtrForTest("A=B", "A=B")
		cfg.Host.Env = []ShellEnvVar{{Name: "BAD=NAME", Value: "v\x00"}}
		cfg.Host.WorkingDir = "/tmp/\x00work"
		require.NoError(t, cfg.validate())
	})
}

func TestShellConfig_DisabledIgnoresInvalid(t *testing.T) {
	t.Run("raw validation is a no-op", func(t *testing.T) {
		cfg := fullyInvalidShellConfigForTest()
		require.NoError(t, cfg.validate())
	})

	t.Run("config validation accepts malformed disabled section", func(t *testing.T) {
		cfg := defaultConfig
		cfg.TgToken = "token"
		cfg.Shell = fullyInvalidShellConfigForTest()
		require.NoError(t, cfg.validate())
	})

	t.Run("production load accepts malformed disabled yaml", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: false
  runtime: bogus
  shell: fish
  timeout: "not-a-duration"
  max_output_bytes: -1
  cri:
    runtimeEndpoint: "http://bad"
    lifetime: "-1s"
    conflictPolicy: Bad
    imagePullPolicy: Bad
    resources:
      limits:
        cpu: "-1"
        memory: "junk"
    securityContext:
      runAsUser: -5
      runAsGroup: -6
      capabilities:
        drop: [""]
    volumes:
      - name: ""
        hostPath:
          path: relative
          type: Bad
    volumeMounts:
      - name: missing
        mountPath: relative
`)
		require.NoError(t, err)
		require.NoError(t, cfg.validate())
	})
}

func TestConfigValidate_Shell(t *testing.T) {
	base := func() Config {
		cfg := defaultConfig
		cfg.TgToken = "test-token"
		cfg.Shell = DefaultShellConfig()
		return cfg
	}

	t.Run("disabled defaults valid", func(t *testing.T) {
		cfg := base()
		require.NoError(t, cfg.validate())
	})

	t.Run("enabled invalid section fails validation", func(t *testing.T) {
		cfg := base()
		cfg.Shell = enabledShellCRIForTest()
		cfg.Shell.CRI.Image = ""
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.cri.image")
	})

	t.Run("enabled valid cri section passes validation", func(t *testing.T) {
		cfg := base()
		cfg.Shell = enabledShellCRIForTest()
		require.NoError(t, cfg.validate())
	})

	t.Run("enabled valid host section passes validation", func(t *testing.T) {
		cfg := base()
		cfg.Shell = enabledShellHostForTest()
		require.NoError(t, cfg.validate())
	})

	t.Run("disabled malformed section passes validation", func(t *testing.T) {
		cfg := base()
		cfg.Shell = fullyInvalidShellConfigForTest()
		require.NoError(t, cfg.validate())
	})

	t.Run("production yaml enabled invalid fails validation", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: ""
`)
		require.NoError(t, err)
		err = cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.cri.image")
	})
}

func TestShellConfig_NoUnderscoreEnvBindings(t *testing.T) {
	t.Run("enabled alone leaves section disabled", func(t *testing.T) {
		t.Setenv("TG_BOT_SHELL_ENABLED", "true")
		cfg, err := loadWorkerYAMLErr(t, "tg_token: token\n")
		require.NoError(t, err)
		assert.False(t, cfg.Shell.Enabled)
		assert.Equal(t, DefaultShellConfig(), cfg.Shell)
	})

	t.Run("underscore names do not populate section", func(t *testing.T) {
		t.Setenv("TG_BOT_SHELL_ENABLED", "true")
		t.Setenv("TG_BOT_SHELL_RUNTIME", "host")
		t.Setenv("TG_BOT_SHELL_CRI_IMAGE", "evil/image:latest")
		t.Setenv("TG_BOT_SHELL_TIMEOUT", "5s")
		cfg, err := loadWorkerYAMLErr(t, "tg_token: token\n")
		require.NoError(t, err)
		assert.Equal(t, DefaultShellConfig(), cfg.Shell)
	})

	t.Run("underscore names do not override yaml", func(t *testing.T) {
		t.Setenv("TG_BOT_SHELL_ENABLED", "false")
		t.Setenv("TG_BOT_SHELL_RUNTIME", "host")
		t.Setenv("TG_BOT_SHELL_CRI_IMAGE", "evil/image:latest")
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
`)
		require.NoError(t, err)
		assert.True(t, cfg.Shell.Enabled)
		assert.Equal(t, "cri", cfg.Shell.Runtime)
		assert.Equal(t, "python:3.13-slim", cfg.Shell.CRI.Image)
	})
}

func TestShellConfig_EffectiveDefaults(t *testing.T) {
	zeroEffective, err := (&ShellConfig{}).Effective()
	require.NoError(t, err)

	assert.Equal(t, "host", zeroEffective.Runtime)
	assert.Equal(t, "bash", zeroEffective.Shell)
	assert.Equal(t, 60*time.Second, zeroEffective.Timeout)
	assert.Equal(t, "60s", zeroEffective.TimeoutText)
	assert.Equal(t, 32768, zeroEffective.MaxOutputBytes)
	assert.Equal(t, []string{"PATH", "HOME", "LANG", "USER", "TZ"}, zeroEffective.Host.InheritEnv)
	assert.NotNil(t, zeroEffective.Host.Env)
	assert.Empty(t, zeroEffective.Host.Env)
	assert.Empty(t, zeroEffective.Host.WorkingDir)
	defaultRaw := DefaultShellConfig()
	defaultEffective, err := defaultRaw.Effective()
	require.NoError(t, err)
	assert.Equal(t, defaultEffective, zeroEffective)

	zeroEffective, err = (&ShellConfig{Runtime: "cri"}).Effective()
	require.NoError(t, err)
	assert.Equal(t, "unix:///run/cri-dockerd.sock", zeroEffective.CRI.RuntimeEndpoint)
	assert.Empty(t, zeroEffective.CRI.InstanceName)
	assert.Equal(t, time.Duration(0), zeroEffective.CRI.Lifetime)
	assert.Equal(t, "0", zeroEffective.CRI.LifetimeText)
	assert.Equal(t, "Error", zeroEffective.CRI.ConflictPolicy)
	assert.Empty(t, zeroEffective.CRI.Image)
	assert.Equal(t, "IfNotPresent", zeroEffective.CRI.ImagePullPolicy)
	assert.NotNil(t, zeroEffective.CRI.Command)
	assert.Empty(t, zeroEffective.CRI.Command)
	assert.NotNil(t, zeroEffective.CRI.Args)
	assert.Empty(t, zeroEffective.CRI.Args)
	assert.Empty(t, zeroEffective.CRI.WorkingDir)
	assert.NotNil(t, zeroEffective.CRI.Env)
	assert.Empty(t, zeroEffective.CRI.Env)
	assert.Equal(t, int64(1000), zeroEffective.CRI.CPULimitMillis)
	assert.Equal(t, int64(1073741824), zeroEffective.CRI.MemoryLimitBytes)
	assert.Nil(t, zeroEffective.CRI.RunAsUser)
	assert.Nil(t, zeroEffective.CRI.RunAsGroup)
	assert.False(t, zeroEffective.CRI.AllowPrivilegeEscalation)
	assert.False(t, zeroEffective.CRI.ReadOnlyRootFilesystem)
	assert.Equal(t, []string{"ALL"}, zeroEffective.CRI.DropCapabilities)
	assert.NotNil(t, zeroEffective.CRI.Volumes)
	assert.Empty(t, zeroEffective.CRI.Volumes)
	assert.NotNil(t, zeroEffective.CRI.VolumeMounts)
	assert.Empty(t, zeroEffective.CRI.VolumeMounts)

	presence := enabledShellCRIForTest()
	presence.Host.InheritEnv = shellStringSlicePtrForTest()
	presence.CRI.SecurityContext.Capabilities.Drop = shellStringSlicePtrForTest()
	presence.CRI.Resources.Limits.CPU = shellStringPtrForTest("0")
	presence.CRI.Resources.Limits.Memory = shellStringPtrForTest("0")
	presenceEffective, err := presence.Effective()
	require.NoError(t, err)
	assert.NotNil(t, presenceEffective.Host.InheritEnv)
	assert.Empty(t, presenceEffective.Host.InheritEnv)
	assert.NotNil(t, presenceEffective.CRI.DropCapabilities)
	assert.Empty(t, presenceEffective.CRI.DropCapabilities)
	assert.Equal(t, int64(0), presenceEffective.CRI.CPULimitMillis)
	assert.Equal(t, int64(0), presenceEffective.CRI.MemoryLimitBytes)

	disabled := DefaultShellConfig()
	disabled.Enabled = false
	disabled.Runtime = "host"
	disabled.Shell = "sh"
	disabledEffective, err := disabled.Effective()
	require.NoError(t, err)
	assert.Equal(t, "host", disabledEffective.Runtime)
	assert.Equal(t, "sh", disabledEffective.Shell)
}

func TestShellConfig_EffectiveDurationText(t *testing.T) {
	shell := enabledShellCRIForTest()
	shell.Timeout = "1m"
	shell.CRI.Lifetime = "1h30m"
	effective, err := shell.Effective()
	require.NoError(t, err)
	assert.Equal(t, time.Minute, effective.Timeout)
	assert.Equal(t, "1m", effective.TimeoutText)
	assert.Equal(t, 90*time.Minute, effective.CRI.Lifetime)
	assert.Equal(t, "1h30m", effective.CRI.LifetimeText)

	shell = enabledShellCRIForTest()
	shell.Timeout = "90s"
	shell.CRI.Lifetime = "0s"
	effective, err = shell.Effective()
	require.NoError(t, err)
	assert.Equal(t, 90*time.Second, effective.Timeout)
	assert.Equal(t, "90s", effective.TimeoutText)
	assert.Equal(t, time.Duration(0), effective.CRI.Lifetime)
	assert.Equal(t, "0s", effective.CRI.LifetimeText)
}

func TestShellConfig_EffectiveErrors(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*ShellConfig)
		want   string
	}{
		{
			name:   "invalid timeout",
			mutate: func(c *ShellConfig) { c.Timeout = "bad" },
			want:   "shell.timeout",
		},
		{
			name:   "invalid lifetime",
			mutate: func(c *ShellConfig) { c.CRI.Lifetime = "bad" },
			want:   "shell.cri.lifetime",
		},
		{
			name: "invalid cpu",
			mutate: func(c *ShellConfig) {
				c.CRI.Resources.Limits.CPU = shellStringPtrForTest("bad")
			},
			want: "shell.cri.resources.limits.cpu",
		},
		{
			name: "invalid memory",
			mutate: func(c *ShellConfig) {
				c.CRI.Resources.Limits.Memory = shellStringPtrForTest("bad")
			},
			want: "shell.cri.resources.limits.memory",
		},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			cfg := enabledShellCRIForTest()
			tt.mutate(&cfg)
			_, err := cfg.Effective()
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.want)
		})
	}
}

func TestConfigString_OmitsShell(t *testing.T) {
	cfg, err := loadWorkerYAMLErr(t, `tg_token: test-token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    env:
      - name: SHELL_ENV_SENTINEL
        value: shell-env-sentinel-value
  host:
    env:
      - name: HOST_SHELL_SENTINEL
        value: host-shell-sentinel-value
`)
	require.NoError(t, err)
	require.NoError(t, cfg.validate())

	out := cfg.String()
	assert.NotContains(t, out, "shell-env-sentinel-value")
	assert.NotContains(t, out, "host-shell-sentinel-value")
	assert.NotContains(t, out, "SHELL_ENV_SENTINEL")
	assert.NotContains(t, out, "HOST_SHELL_SENTINEL")
	assert.NotContains(t, out, "unix:///run/cri-dockerd.sock")
	assert.NotContains(t, strings.ToLower(out), "shell")
}

func TestShellConfig_SecurityIDDecodeRejectsInvalid(t *testing.T) {
	cases := []struct {
		name string
		yaml string
		key  string
	}{
		{
			name: "fractional negative runAsUser",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: -0.5
`,
			key: "shell.cri.securityContext.runAsUser",
		},
		{
			name: "fractional positive runAsUser",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: 0.5
`,
			key: "shell.cri.securityContext.runAsUser",
		},
		{
			name: "fractional negative runAsGroup",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: 1000
      runAsGroup: -0.5
`,
			key: "shell.cri.securityContext.runAsGroup",
		},
		{
			name: "int64 overflow runAsUser",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: 9223372036854775808
`,
			key: "shell.cri.securityContext.runAsUser",
		},
		{
			name: "int64 overflow runAsGroup",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: 1000
      runAsGroup: 9223372036854775808
`,
			key: "shell.cri.securityContext.runAsGroup",
		},
		{
			name: "string garbage runAsUser",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: not-a-number
`,
			key: "shell.cri.securityContext.runAsUser",
		},
		{
			name: "numeric string runAsUser",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: "1000"
`,
			key: "shell.cri.securityContext.runAsUser",
		},
		{
			name: "boolean runAsUser",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: true
`,
			key: "shell.cri.securityContext.runAsUser",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := loadWorkerYAMLErr(t, tc.yaml)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.key)
			assert.Contains(t, strings.ToLower(err.Error()), "integer")
		})
	}

	t.Run("whole struct decode rejects fractional id", func(t *testing.T) {
		v := viper.New()
		v.SetConfigType("yaml")
		require.NoError(t, v.ReadConfig(strings.NewReader(`tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: -0.5
`)))
		setDefaults(v)
		cfg := &Config{Shell: DefaultShellConfig()}
		err := v.Unmarshal(cfg)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.cri.securityContext.runAsUser")
		assert.Contains(t, strings.ToLower(err.Error()), "integer")
	})
}

func TestShellConfig_SecurityIDDecodeValid(t *testing.T) {
	cases := []struct {
		name string
		yaml string
		want int64
	}{
		{
			name: "explicit zero ids",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: 0
      runAsGroup: 0
`,
			want: 0,
		},
		{
			name: "positive ids",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: 1000
      runAsGroup: 2000
`,
			want: 1000,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := loadWorkerYAMLErr(t, tc.yaml)
			require.NoError(t, err)
			require.NoError(t, cfg.validate())
			require.NotNil(t, cfg.Shell.CRI.SecurityContext.RunAsUser)
			require.NotNil(t, cfg.Shell.CRI.SecurityContext.RunAsGroup)
			assert.Equal(t, tc.want, *cfg.Shell.CRI.SecurityContext.RunAsUser)
			if tc.want == 0 {
				assert.Equal(t, int64(0), *cfg.Shell.CRI.SecurityContext.RunAsGroup)
			} else {
				assert.Equal(t, int64(2000), *cfg.Shell.CRI.SecurityContext.RunAsGroup)
			}
			effective, err := cfg.Shell.Effective()
			require.NoError(t, err)
			require.NotNil(t, effective.CRI.RunAsUser)
			require.NotNil(t, effective.CRI.RunAsGroup)
			assert.Equal(t, tc.want, *effective.CRI.RunAsUser)
		})
	}
}

func TestShellConfig_DisabledMalformedTypesIgnored(t *testing.T) {
	cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: false
  runtime: [bad]
  shell: 5
  timeout: [bad]
  max_output_bytes: notanint
  host:
    inheritEnv: not-a-list
    env: 5
    workingDir: [bad]
  cri:
    lifetime: [bad]
    resources: 5
    securityContext:
      runAsUser: bad
      runAsGroup: 1.5
      capabilities:
        drop: not-a-list
    volumes: not-a-list
    volumeMounts: 5
`)
	require.NoError(t, err)
	require.NoError(t, cfg.validate())
	assert.Equal(t, DefaultShellConfig(), cfg.Shell)
	assert.False(t, cfg.Shell.Enabled)
}

func TestShellConfig_UnselectedRuntimeMalformedIgnored(t *testing.T) {
	t.Run("host runtime ignores malformed cri block", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  runtime: host
  host:
    inheritEnv: [PATH]
  cri:
    lifetime: [bad]
    resources:
      limits:
        cpu: bad
        memory: [bad]
    securityContext:
      runAsUser: bad
      capabilities:
        drop: not-a-list
    volumes: not-a-list
`)
		require.NoError(t, err)
		require.NoError(t, cfg.validate())
		effective, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, "host", effective.Runtime)
		assert.Equal(t, []string{"PATH"}, effective.Host.InheritEnv)
	})

	t.Run("cri runtime ignores malformed host block", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
  host:
    inheritEnv: not-a-list
    env: 42
    workingDir: [bad]
`)
		require.NoError(t, err)
		require.NoError(t, cfg.validate())
		effective, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, "cri", effective.Runtime)
		assert.Equal(t, "python:3.13-slim", effective.CRI.Image)
	})

	t.Run("host effective skips malformed cri values in struct", func(t *testing.T) {
		cfg := enabledShellHostForTest()
		cfg.CRI.Lifetime = "bad"
		cfg.CRI.Resources.Limits.CPU = shellStringPtrForTest("bad")
		cfg.CRI.Resources.Limits.Memory = shellStringPtrForTest("bad")
		require.NoError(t, cfg.validate())
		_, err := cfg.Effective()
		require.NoError(t, err)
	})
}

func TestShellConfig_EnabledSelectedMalformedRejected(t *testing.T) {
	cases := []struct {
		name     string
		yaml     string
		key      string
		wantWord string
	}{
		{
			name: "max_output_bytes wrong type",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: host
  max_output_bytes: notanint
`,
			key:      "shell.max_output_bytes",
			wantWord: "integer",
		},
		{
			name: "cri lifetime wrong type",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    lifetime: [bad]
`,
			key:      "shell.cri.lifetime",
			wantWord: "string",
		},
		{
			name: "cri cpu wrong type",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    resources:
      limits:
        cpu: [bad]
`,
			key:      "shell.cri.resources.limits.cpu",
			wantWord: "quantity",
		},
		{
			name: "cri runAsUser wrong type",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: bad
`,
			key:      "shell.cri.securityContext.runAsUser",
			wantWord: "integer",
		},
		{
			name: "cri securityContext wrong type",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext: 5
`,
			key:      "shell.cri.securityContext",
			wantWord: "mapping",
		},
		{
			name: "host inheritEnv wrong type",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: host
  host:
    inheritEnv: not-a-list
`,
			key:      "shell.host.inheritEnv",
			wantWord: "list",
		},
		{
			name: "host env wrong type",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: host
  host:
    env: 5
`,
			key:      "shell.host.env",
			wantWord: "list",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := loadWorkerYAMLErr(t, tc.yaml)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.key)
			assert.Contains(t, strings.ToLower(err.Error()), tc.wantWord)
		})
	}
}

func TestShellConfig_RuntimeEndpointErrorHidesConfiguredValue(t *testing.T) {
	cases := []struct {
		name      string
		endpoint  string
		sentinels []string
	}{
		{
			name:      "userinfo",
			endpoint:  "unix://secret-user:secret-token@/run/cri.sock",
			sentinels: []string{"secret-user", "secret-token", "secret"},
		},
		{
			name:      "query",
			endpoint:  "unix:///run/cri.sock?token=query-SENTINEL",
			sentinels: []string{"query-SENTINEL", "token="},
		},
		{
			name:      "fragment",
			endpoint:  "unix:///run/cri.sock#fragment-SENTINEL",
			sentinels: []string{"fragment-SENTINEL"},
		},
		{
			name:      "percent escape parse error",
			endpoint:  "unix:///%zz-SENTINEL",
			sentinels: []string{"%zz", "SENTINEL", "invalid URL escape"},
		},
		{
			name:      "non unix scheme",
			endpoint:  "http://host-SENTINEL/run.sock",
			sentinels: []string{"host-SENTINEL", "http://"},
		},
		{
			name:      "non empty host",
			endpoint:  "unix://host-SENTINEL/run.sock",
			sentinels: []string{"host-SENTINEL"},
		},
		{
			name:      "percent encoded NUL in path",
			endpoint:  "unix:///run/%00-SENTINEL/cri.sock",
			sentinels: []string{"%00", "SENTINEL"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := enabledShellCRIForTest()
			cfg.CRI.RuntimeEndpoint = tc.endpoint
			err := cfg.validate()
			require.Error(t, err)
			assert.Contains(t, err.Error(), "shell.cri.runtimeEndpoint")
			for _, sentinel := range tc.sentinels {
				assert.NotContains(t, err.Error(), sentinel)
			}
		})
	}
}

func TestShellConfig_QuantityOverflowRejected(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*ShellConfig)
		key    string
	}{
		{
			name: "cpu overflow",
			mutate: func(c *ShellConfig) {
				c.CRI.Resources.Limits.CPU = shellStringPtrForTest("10Ei")
			},
			key: "shell.cri.resources.limits.cpu",
		},
		{
			name: "memory overflow",
			mutate: func(c *ShellConfig) {
				c.CRI.Resources.Limits.Memory = shellStringPtrForTest("10Ei")
			},
			key: "shell.cri.resources.limits.memory",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := enabledShellCRIForTest()
			tc.mutate(&cfg)
			err := cfg.validate()
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.key)
			assert.Contains(t, err.Error(), "out of range")
			assert.Contains(t, err.Error(), "signed 64-bit")

			_, err = cfg.Effective()
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.key)
			assert.Contains(t, err.Error(), "out of range")
			assert.Contains(t, err.Error(), "signed 64-bit")
		})
	}
}

func TestShellConfig_ProductionLoadQuantityOverflow(t *testing.T) {
	cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    resources:
      limits:
        cpu: "10Ei"
        memory: "10Ei"
`)
	require.NoError(t, err)
	err = cfg.validate()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "shell.cri.resources.limits.cpu")
	assert.Contains(t, err.Error(), "out of range")

	_, err = cfg.Shell.Effective()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "shell.cri.resources.limits.cpu")
	assert.Contains(t, err.Error(), "out of range")
}

func TestShellConfig_SeccompProfileDecodeValidationAndEffective(t *testing.T) {
	t.Run("default effective profile", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, "tg_token: token\n")
		require.NoError(t, err)
		effective, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, ShellSeccompProfile{Type: "RuntimeDefault"}, effective.CRI.SeccompProfile)
	})

	valid := []struct {
		name string
		yaml string
		want ShellSeccompProfile
	}{
		{
			name: "explicit runtime default",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      seccompProfile:
        type: RuntimeDefault
`,
			want: ShellSeccompProfile{Type: "RuntimeDefault"},
		},
		{
			name: "localhost absolute profile",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      seccompProfile:
        type: Localhost
        localhostProfile: /etc/seccomp/shell.json
`,
			want: ShellSeccompProfile{Type: "Localhost", LocalhostProfile: "/etc/seccomp/shell.json"},
		},
		{
			name: "unconfined",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      seccompProfile:
        type: Unconfined
`,
			want: ShellSeccompProfile{Type: "Unconfined"},
		},
	}
	for _, tc := range valid {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := loadWorkerYAMLErr(t, tc.yaml)
			require.NoError(t, err)
			require.NoError(t, cfg.validate())
			effective, err := cfg.Shell.Effective()
			require.NoError(t, err)
			assert.Equal(t, tc.want, effective.CRI.SeccompProfile)
		})
	}

	invalid := []struct {
		name string
		yaml string
		want string
	}{
		{
			name: "unknown type",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      seccompProfile:
        type: OCI
`,
			want: "shell.cri.securityContext.seccompProfile.type",
		},
		{
			name: "localhost missing path",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      seccompProfile:
        type: Localhost
`,
			want: "shell.cri.securityContext.seccompProfile.localhostProfile",
		},
		{
			name: "localhost relative path",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      seccompProfile:
        type: Localhost
        localhostProfile: etc/seccomp.json
`,
			want: "shell.cri.securityContext.seccompProfile.localhostProfile",
		},
		{
			name: "localhost non-clean path",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      seccompProfile:
        type: Localhost
        localhostProfile: /etc/../seccomp.json
`,
			want: "shell.cri.securityContext.seccompProfile.localhostProfile",
		},
		{
			name: "runtime default with localhost profile",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      seccompProfile:
        type: RuntimeDefault
        localhostProfile: /etc/seccomp.json
`,
			want: "shell.cri.securityContext.seccompProfile.localhostProfile",
		},
		{
			name: "unconfined with localhost profile",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      seccompProfile:
        type: Unconfined
        localhostProfile: /etc/seccomp.json
`,
			want: "shell.cri.securityContext.seccompProfile.localhostProfile",
		},
		{
			name: "wrong type mapping",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      seccompProfile: RuntimeDefault
`,
			want: "shell.cri.securityContext.seccompProfile",
		},
		{
			name: "wrong field type",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      seccompProfile:
        type: 5
`,
			want: "shell.cri.securityContext.seccompProfile.type",
		},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := loadWorkerYAMLErr(t, tc.yaml)
			if err == nil {
				err = cfg.validate()
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.want)
		})
	}
}

func TestShellConfig_EmptyDirDecodeValidationAndEffective(t *testing.T) {
	t.Run("emptyDir volume and root accepted", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    emptyDirRoot: /var/lib/tg-harness/shell
    volumes:
      - name: scratch
        emptyDir: {}
      - name: data
        hostPath:
          path: /srv/data
          type: Directory
    volumeMounts:
      - name: scratch
        mountPath: /scratch
      - name: data
        mountPath: /data
        readOnly: true
`)
		require.NoError(t, err)
		require.NoError(t, cfg.validate())
		effective, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, "/var/lib/tg-harness/shell", effective.CRI.EmptyDirRoot)
		require.Len(t, effective.CRI.Volumes, 2)
		require.NotNil(t, effective.CRI.Volumes[0].EmptyDir)
		assert.Nil(t, effective.CRI.Volumes[1].EmptyDir)
	})

	t.Run("emptyDirRoot without emptyDir volume accepted", func(t *testing.T) {
		cfg := enabledShellCRIForTest()
		cfg.CRI.EmptyDirRoot = "/var/lib/tg-harness/shell"
		cfg.CRI.SecurityContext.ReadOnlyRootFilesystem = true
		require.NoError(t, cfg.validate())
	})

	t.Run("emptyDirRoot clean absolute validation", func(t *testing.T) {
		for _, root := range []string{"relative", "/var/lib/../shell", "/var/lib/shell/", "/var/lib/\x00shell"} {
			cfg := enabledShellCRIForTest()
			cfg.CRI.EmptyDirRoot = root
			err := cfg.validate()
			require.Error(t, err, root)
			assert.Contains(t, err.Error(), "shell.cri.emptyDirRoot")
		}
	})

	t.Run("reserved implicit tmp volume name rejected", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    emptyDirRoot: /var/lib/tg-harness/shell
    volumes:
      - name: tg-harness-tmp
        emptyDir: {}
    volumeMounts:
      - name: tg-harness-tmp
        mountPath: /tmp
`)
		require.NoError(t, err)
		err = cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.cri.volumes[0].name")
		assert.Contains(t, err.Error(), "tg-harness-tmp")
		assert.Contains(t, err.Error(), "reserved")
	})

	invalid := []struct {
		name string
		yaml string
		want string
	}{
		{
			name: "emptyDir requires root",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    volumes:
      - name: scratch
        emptyDir: {}
`,
			want: "shell.cri.emptyDirRoot",
		},
		{
			name: "emptyDir options rejected",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    emptyDirRoot: /var/lib/tg-harness/shell
    volumes:
      - name: scratch
        emptyDir:
          medium: Memory
`,
			want: "shell.cri.volumes[0].emptyDir",
		},
		{
			name: "emptyDir non-mapping rejected",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    emptyDirRoot: /var/lib/tg-harness/shell
    volumes:
      - name: scratch
        emptyDir: yes
`,
			want: "shell.cri.volumes[0].emptyDir",
		},
		{
			name: "empty hostPath and emptyDir are still two sources",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    emptyDirRoot: /var/lib/tg-harness/shell
    volumes:
      - {name: scratch, hostPath: {}, emptyDir: {}}
`,
			want: "shell.cri.volumes[0]",
		},
		{
			name: "both sources rejected",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    emptyDirRoot: /var/lib/tg-harness/shell
    volumes:
      - name: scratch
        emptyDir: {}
        hostPath:
          path: /srv/data
          type: Directory
`,
			want: "shell.cri.volumes[0]",
		},
		{
			name: "emptyDirRoot wrong type rejected",
			yaml: `tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    emptyDirRoot: 5
`,
			want: "shell.cri.emptyDirRoot",
		},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := loadWorkerYAMLErr(t, tc.yaml)
			if err == nil {
				err = cfg.validate()
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.want)
		})
	}
}

func TestShellConfig_HostPathCleanPathValidation(t *testing.T) {
	for _, hostPath := range []string{"/data/", "/data/../data", "/./data"} {
		t.Run(hostPath, func(t *testing.T) {
			cfg := enabledShellCRIForTest()
			cfg.CRI.Volumes = []ShellVolume{{
				Name:     "data",
				HostPath: ShellHostPath{Path: hostPath, Type: "Directory"},
			}}
			err := cfg.validate()
			require.Error(t, err)
			assert.Contains(t, err.Error(), "shell.cri.volumes[0].hostPath.path")
			assert.Contains(t, err.Error(), "clean")
		})
	}
}

func TestShellConfig_SecurityIDDecodeRejectsIntegralFloats(t *testing.T) {
	cases := []struct {
		name  string
		value string
	}{
		{name: "integral positive float", value: "1000.0"},
		{name: "integral zero float", value: "0.0"},
		{name: "scientific notation", value: "1e3"},
		{name: "positive infinity", value: ".inf"},
		{name: "negative infinity", value: "-.inf"},
		{name: "nan", value: ".nan"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg, err := loadWorkerYAMLErr(t, fmt.Sprintf(`tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: %s
`, tc.value))
			require.Error(t, err, "production load must reject runAsUser %s", tc.value)
			assert.Contains(t, err.Error(), "shell.cri.securityContext.runAsUser")
			assert.Contains(t, strings.ToLower(err.Error()), "integer")
			_ = cfg

			v := viper.New()
			v.SetConfigType("yaml")
			require.NoError(t, v.ReadConfig(strings.NewReader(fmt.Sprintf(`tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: %s
`, tc.value))))
			setDefaults(v)
			whole := &Config{Shell: DefaultShellConfig()}
			err = v.Unmarshal(whole)
			require.Error(t, err, "whole-struct decode must reject runAsUser %s", tc.value)
			assert.Contains(t, err.Error(), "shell.cri.securityContext.runAsUser")
			assert.Contains(t, strings.ToLower(err.Error()), "integer")
		})
	}

	t.Run("runAsGroup integral float rejected", func(t *testing.T) {
		v := viper.New()
		v.SetConfigType("yaml")
		require.NoError(t, v.ReadConfig(strings.NewReader(`tg_token: token
shell:
  enabled: true
  runtime: cri
  cri:
    image: python:3.13-slim
    securityContext:
      runAsUser: 1000
      runAsGroup: 1000.0
`)))
		setDefaults(v)
		whole := &Config{Shell: DefaultShellConfig()}
		err := v.Unmarshal(whole)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.cri.securityContext.runAsGroup")
		assert.Contains(t, strings.ToLower(err.Error()), "integer")
	})
}
