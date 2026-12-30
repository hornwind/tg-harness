package config

import (
	"fmt"
	"os"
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
	cfg.CRI = &ShellGlobalCRIConfig{RuntimeEndpoint: "unix:///run/cri-dockerd.sock"}
	cfg.Environments = map[string]ShellEnvironmentConfig{
		"local": {
			Runtime: "cri",
			CRI:     ShellCRIConfig{Image: "python:3.13-slim"},
		},
	}
	return cfg
}

func enabledShellHostForTest() ShellConfig {
	cfg := DefaultShellConfig()
	cfg.Enabled = true
	cfg.Environments = map[string]ShellEnvironmentConfig{
		"local": {Runtime: "host"},
	}
	return cfg
}

func shellTestMutateEnvironment(cfg *ShellConfig, mutate func(*ShellEnvironmentConfig)) {
	environment := cfg.Environments["local"]
	mutate(&environment)
	cfg.Environments["local"] = environment
}

func shellLoadPass1Only(t *testing.T, yamlStr string) (*Config, error) {
	t.Helper()
	v := viper.New()
	v.SetConfigType("yaml")
	require.NoError(t, bindEnvironment(v))
	require.NoError(t, v.ReadConfig(strings.NewReader(yamlStr)))
	setDefaults(v)
	cfg := &Config{}
	if err := loadFromViper(v, cfg); err != nil {
		return cfg, err
	}
	return cfg, nil
}

func shellLoad(t *testing.T, yamlStr string) (*Config, error) {
	t.Helper()
	cfg, err := loadWorkerYAMLErr(t, yamlStr)
	if err != nil {
		return cfg, err
	}
	if err := cfg.validate(); err != nil {
		return cfg, err
	}
	return cfg, nil
}

func shellMustLoad(t *testing.T, yamlStr string) *Config {
	t.Helper()
	cfg, err := shellLoad(t, yamlStr)
	require.NoError(t, err)
	return cfg
}

func TestShellConfig_Defaults(t *testing.T) {
	cfg, err := loadWorkerYAMLErr(t, "tg_token: token\n")
	require.NoError(t, err)
	assert.Equal(t, DefaultShellConfig(), cfg.Shell)
	assert.Equal(t, DefaultShellConfig(), defaultConfig.Shell)
	assert.False(t, cfg.Shell.Enabled)

	snapshot, err := cfg.Shell.Effective()
	require.NoError(t, err)
	assert.Equal(t, "host", snapshot.DefaultEnvironment)
	require.Len(t, snapshot.Environments, 1)
	assert.Nil(t, snapshot.CRI)
	effective := snapshot.Environments["host"]
	assert.Equal(t, "host", effective.Name)
	assert.Equal(t, "host", effective.Runtime)
	assert.Equal(t, "bash", effective.Shell)
	assert.Equal(t, 60*time.Second, effective.Timeout)
	assert.Equal(t, "60s", effective.TimeoutText)
	assert.Equal(t, 32768, effective.MaxOutputBytes)
	assert.Equal(t, []string{"PATH", "HOME", "LANG", "USER", "TZ"}, effective.Host.InheritEnv)
	assert.NotNil(t, effective.Host.Env)
	assert.Empty(t, effective.Host.Env)
	assert.Empty(t, effective.Host.WorkingDir)
	assert.Equal(t, "unix:///run/cri-dockerd.sock", effective.CRI.RuntimeEndpoint)
	assert.Empty(t, effective.CRI.InstanceName)
	assert.Equal(t, time.Duration(0), effective.CRI.Lifetime)
	assert.Empty(t, effective.CRI.LifetimeText)
	assert.Equal(t, "Error", effective.CRI.ConflictPolicy)
	assert.Empty(t, effective.CRI.Image)
	assert.Equal(t, "IfNotPresent", effective.CRI.ImagePullPolicy)
	assert.NotNil(t, effective.CRI.Command)
	assert.Empty(t, effective.CRI.Command)
	assert.NotNil(t, effective.CRI.Args)
	assert.Empty(t, effective.CRI.Args)
	assert.NotNil(t, effective.CRI.Env)
	assert.Empty(t, effective.CRI.Env)
	assert.Equal(t, int64(0), effective.CRI.CPULimitMillis)
	assert.Equal(t, int64(0), effective.CRI.MemoryLimitBytes)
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

	zeroSnapshot, err := (&ShellConfig{}).Effective()
	require.NoError(t, err)
	assert.Equal(t, snapshot, zeroSnapshot)

	criRaw := enabledShellCRIForTest()
	criSnapshot, err := criRaw.Effective()
	require.NoError(t, err)
	require.NotNil(t, criSnapshot.CRI)
	assert.Equal(t, "unix:///run/cri-dockerd.sock", criSnapshot.CRI.RuntimeEndpoint)
	assert.Empty(t, criSnapshot.CRI.InstanceName)
	assert.Empty(t, criSnapshot.CRI.EmptyDirRoot)
	assert.False(t, criSnapshot.CRI.PruneUnconfiguredEnvironments)
	cri := criSnapshot.Environments["local"].CRI
	assert.Equal(t, time.Duration(0), cri.Lifetime)
	assert.Equal(t, "0", cri.LifetimeText)
	assert.Equal(t, "Error", cri.ConflictPolicy)
	assert.Equal(t, "IfNotPresent", cri.ImagePullPolicy)
	assert.Equal(t, int64(1000), cri.CPULimitMillis)
	assert.Equal(t, int64(1073741824), cri.MemoryLimitBytes)
	assert.Equal(t, []string{"ALL"}, cri.DropCapabilities)
	assert.Equal(t, ShellSeccompProfile{Type: "RuntimeDefault"}, cri.SeccompProfile)

	disabled := DefaultShellConfig()
	disabled.Enabled = false
	disabled.Environments = map[string]ShellEnvironmentConfig{
		"local": {Runtime: "host", Shell: "sh"},
	}
	disabledSnapshot, err := disabled.Effective()
	require.NoError(t, err)
	assert.Equal(t, "sh", disabledSnapshot.Environments[disabledSnapshot.DefaultEnvironment].Shell)
}

func TestShellConfig_MinimalEnabledHostAndLeafDefaults(t *testing.T) {
	cfg := shellMustLoad(t, "tg_token: token\nshell:\n  enabled: true\n")
	assert.True(t, cfg.Shell.Enabled)
	assert.Nil(t, cfg.Shell.CRI)
	assert.Nil(t, cfg.Shell.Environments)
	snapshot, err := cfg.Shell.Effective()
	require.NoError(t, err)
	assert.Equal(t, "host", snapshot.DefaultEnvironment)
	require.Len(t, snapshot.Environments, 1)
	host := snapshot.Environments["host"]
	assert.Equal(t, "host", host.Name)
	assert.Equal(t, "host", host.Runtime)
	assert.Equal(t, "bash", host.Shell)
	assert.Equal(t, 60*time.Second, host.Timeout)
	assert.Equal(t, 32768, host.MaxOutputBytes)

	v := viper.New()
	setDefaults(v)
	keys := v.AllKeys()
	for _, key := range keys {
		if !strings.HasPrefix(key, "shell.") {
			continue
		}
		assert.NotEqual(t, "shell.runtime", key)
		assert.False(t, strings.HasPrefix(key, "shell.host."), key)
		assert.False(t, strings.HasPrefix(key, "shell.cri."), key)
		assert.NotEqual(t, "shell.default_environment", key)
		assert.False(t, strings.HasPrefix(key, "shell.environments"), key)
	}
	for _, key := range []string{"shell.enabled", "shell.shell", "shell.timeout", "shell.max_output_bytes"} {
		assert.Contains(t, keys, key)
	}
}

func TestShellDocsExamples(t *testing.T) {
	check := func(t *testing.T, example string) {
		t.Helper()
		cfg := shellMustLoad(t, "tg_token: token\n"+example)
		require.True(t, cfg.Shell.Enabled)
		_, err := cfg.Shell.Effective()
		require.NoError(t, err)
	}
	for _, file := range []string{"configuration.md", "cri-dockerd.md"} {
		t.Run(file, func(t *testing.T) {
			data, err := os.ReadFile("../../docs/" + file)
			require.NoError(t, err)
			blocks := strings.Split(string(data), "```yaml\nshell:\n")
			require.Greater(t, len(blocks), 1)
			for _, block := range blocks[1:] {
				body, _, closed := strings.Cut(block, "\n```")
				require.True(t, closed)
				check(t, "shell:\n"+body)
			}
		})
	}
	t.Run("config-template.yaml", func(t *testing.T) {
		data, err := os.ReadFile("../../config-template.yaml")
		require.NoError(t, err)
		template := viper.New()
		template.SetConfigType("yaml")
		require.NoError(t, template.ReadConfig(strings.NewReader(string(data))))
		require.False(t, template.InConfig("shell"))

		_, section, found := strings.Cut(string(data), "\n# shell:\n")
		require.True(t, found)
		body, _, _ := strings.Cut(section, "\n#\n")
		example := strings.ReplaceAll("shell:\n"+body, "\n# ", "\n")
		// Enable the commented example so the loader validates every entry.
		check(t, strings.Replace(example, "enabled: false", "enabled: true", 1))
	})
}

func TestShellConfig_CanonicalMixedExample(t *testing.T) {
	cfg := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  default_environment: development
  shell: bash
  timeout: 60s
  max_output_bytes: 32768
  cri:
    runtimeEndpoint: unix:///run/cri-dockerd.sock
    instanceName: my-workspace
    emptyDirRoot: /var/lib/tg-harness
    pruneUnconfiguredEnvironments: false
  environments:
    host:
      runtime: host
      description: Local project files
      host:
        workingDir: .
        inheritEnv: [PATH, HOME, LANG, USER, TZ]
    development:
      runtime: cri
      description: Debian shell with a temporary workspace
      timeout: 300s
      max_output_bytes: 131072
      cri:
        image: docker.io/library/debian:bookworm-slim
        command: ["sleep"]
        args: ["infinity"]
        workingDir: /workspace
        lifetime: 24h
        prewarm: true
        conflictPolicy: Error
        volumes:
          - name: workspace
            emptyDir: {}
        volumeMounts:
          - name: workspace
            mountPath: /workspace
`)
	snapshot, err := cfg.Shell.Effective()
	require.NoError(t, err)
	assert.Equal(t, "development", snapshot.DefaultEnvironment)
	require.Len(t, snapshot.Environments, 2)
	require.NotNil(t, snapshot.CRI)
	assert.Equal(t, "unix:///run/cri-dockerd.sock", snapshot.CRI.RuntimeEndpoint)
	assert.Equal(t, "my-workspace", snapshot.CRI.InstanceName)
	assert.Equal(t, "/var/lib/tg-harness", snapshot.CRI.EmptyDirRoot)
	assert.False(t, snapshot.CRI.PruneUnconfiguredEnvironments)

	host := snapshot.Environments["host"]
	assert.Equal(t, "host", host.Name)
	assert.Equal(t, "Local project files", host.Description)
	assert.Equal(t, "host", host.Runtime)
	assert.Equal(t, "bash", host.Shell)
	assert.Equal(t, 60*time.Second, host.Timeout)
	assert.Equal(t, 32768, host.MaxOutputBytes)
	assert.Equal(t, ".", host.Host.WorkingDir)
	assert.Equal(t, []string{"PATH", "HOME", "LANG", "USER", "TZ"}, host.Host.InheritEnv)
	assert.False(t, host.Prewarm)

	development := snapshot.Environments["development"]
	assert.Equal(t, "development", development.Name)
	assert.Equal(t, "Debian shell with a temporary workspace", development.Description)
	assert.Equal(t, "cri", development.Runtime)
	assert.Equal(t, "bash", development.Shell)
	assert.Equal(t, 300*time.Second, development.Timeout)
	assert.Equal(t, "300s", development.TimeoutText)
	assert.Equal(t, 131072, development.MaxOutputBytes)
	assert.True(t, development.Prewarm)
	assert.Equal(t, "docker.io/library/debian:bookworm-slim", development.CRI.Image)
	assert.Equal(t, []string{"sleep"}, development.CRI.Command)
	assert.Equal(t, []string{"infinity"}, development.CRI.Args)
	assert.Equal(t, "/workspace", development.CRI.WorkingDir)
	assert.Equal(t, 24*time.Hour, development.CRI.Lifetime)
	assert.Equal(t, "24h", development.CRI.LifetimeText)
	assert.Equal(t, "Error", development.CRI.ConflictPolicy)
	assert.Equal(t, "unix:///run/cri-dockerd.sock", development.CRI.RuntimeEndpoint)
	assert.Equal(t, "my-workspace", development.CRI.InstanceName)
	assert.Equal(t, "/var/lib/tg-harness", development.CRI.EmptyDirRoot)
	require.Len(t, development.CRI.Volumes, 1)
	assert.Equal(t, "workspace", development.CRI.Volumes[0].Name)
	require.NotNil(t, development.CRI.Volumes[0].EmptyDir)
	require.Len(t, development.CRI.VolumeMounts, 1)
	assert.Equal(t, "/workspace", development.CRI.VolumeMounts[0].MountPath)
}

func TestShellConfig_SelectionAndEnvironmentNames(t *testing.T) {
	t.Run("explicit mapping replaces built-in host", func(t *testing.T) {
		cfg := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  environments:
    development:
      runtime: host
`)
		snapshot, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, "development", snapshot.DefaultEnvironment)
		require.Len(t, snapshot.Environments, 1)
		assert.NotContains(t, snapshot.Environments, "host")
		assert.Equal(t, "development", snapshot.Environments["development"].Name)
	})

	t.Run("explicit default host with implicit host", func(t *testing.T) {
		cfg := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  default_environment: host
`)
		snapshot, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, "host", snapshot.DefaultEnvironment)
		require.Len(t, snapshot.Environments, 1)
	})

	for _, name := range []string{"a", "123", "volumes", strings.Repeat("x", 63)} {
		t.Run(fmt.Sprintf("valid name %s", name), func(t *testing.T) {
			cfg := shellMustLoad(t, fmt.Sprintf(`tg_token: token
shell:
  enabled: true
  environments:
    %q:
      runtime: host
`, name))
			snapshot, err := cfg.Shell.Effective()
			require.NoError(t, err)
			assert.Equal(t, name, snapshot.DefaultEnvironment)
			assert.Equal(t, name, snapshot.Environments[name].Name)
		})
	}

	t.Run("multiple host entries with explicit default", func(t *testing.T) {
		cfg := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  default_environment: "123"
  environments:
    host: {runtime: host}
    "123": {runtime: host}
`)
		snapshot, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, "123", snapshot.DefaultEnvironment)
		assert.Len(t, snapshot.Environments, 2)
	})

	t.Run("declaration names normalize lowercase", func(t *testing.T) {
		cfg := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  default_environment: development
  environments:
    Development:
      runtime: host
      description: Mixed Case Value
`)
		snapshot, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, "development", snapshot.DefaultEnvironment)
		environment, ok := snapshot.Environments["development"]
		require.True(t, ok)
		assert.Equal(t, "development", environment.Name)
		assert.Equal(t, "Mixed Case Value", environment.Description)
	})

	t.Run("default selection errors", func(t *testing.T) {
		cases := []struct {
			name string
			yaml string
			want string
		}{
			{
				name: "multiple without default",
				yaml: `tg_token: token
shell:
  enabled: true
  environments:
    one: {runtime: host}
    two: {runtime: host}
`,
				want: "shell.default_environment",
			},
			{
				name: "implicit default missing",
				yaml: `tg_token: token
shell:
  enabled: true
  default_environment: other
`,
				want: "shell.default_environment",
			},
			{
				name: "explicit default missing",
				yaml: `tg_token: token
shell:
  enabled: true
  default_environment: missing
  environments:
    local: {runtime: host}
`,
				want: "shell.default_environment",
			},
			{
				name: "mixed case default rejected",
				yaml: `tg_token: token
shell:
  enabled: true
  default_environment: Development
  environments:
    Development: {runtime: host}
`,
				want: "shell.default_environment",
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				_, err := shellLoad(t, tc.yaml)
				require.Error(t, err)
				assert.Contains(t, err.Error(), tc.want)
			})
		}
	})

	t.Run("programmatic keys normalize and mismatch stays exact", func(t *testing.T) {
		raw := DefaultShellConfig()
		raw.Enabled = true
		raw.Environments = map[string]ShellEnvironmentConfig{
			"Prod": {Runtime: "host"},
		}
		raw.DefaultEnvironment = "Prod"
		_, err := raw.Effective()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.default_environment")
		raw.DefaultEnvironment = "prod"
		snapshot, err := raw.Effective()
		require.NoError(t, err)
		assert.Equal(t, "prod", snapshot.DefaultEnvironment)
	})

	t.Run("case variants collide after normalization", func(t *testing.T) {
		const want = "shell.environments.prod duplicates another environment name"
		var decoded ShellConfig
		err := decoded.UnmarshalMapstructure(map[string]any{
			"enabled": true,
			"environments": map[string]any{
				"Prod": map[string]any{"runtime": "host"},
				"prod": map[string]any{"runtime": "host"},
			},
		})
		require.ErrorContains(t, err, want)

		raw := DefaultShellConfig()
		raw.Enabled = true
		raw.Environments = map[string]ShellEnvironmentConfig{
			"Prod": {Runtime: "host"},
			"prod": {Runtime: "host"},
		}
		require.ErrorContains(t, raw.validate(), want)
		_, err = raw.Effective()
		require.ErrorContains(t, err, want)
	})
}

func TestShellConfig_EnvironmentInheritanceAndDefaults(t *testing.T) {
	cfg := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  shell: zsh
  timeout: 60s
  max_output_bytes: 1024
  default_environment: longer
  cri:
    instanceName: config-test
    runtimeEndpoint: unix:///tmp/cri.sock
    emptyDirRoot: /var/lib/shell/empty
    pruneUnconfiguredEnvironments: true
  environments:
    shorter:
      runtime: host
      description: Source checkout
      timeout: 10s
      max_output_bytes: 64
      host:
        inheritEnv: []
        env:
          - name: TEST
            value: ""
    longer:
      runtime: cri
      shell: sh
      timeout: 90s
      max_output_bytes: 2048
      cri:
        image: test
        prewarm: true
        lifetime: 24h
    inherited:
      runtime: host
`)
	snapshot, err := cfg.Shell.Effective()
	require.NoError(t, err)
	assert.Equal(t, "longer", snapshot.DefaultEnvironment)
	require.Len(t, snapshot.Environments, 3)
	require.NotNil(t, snapshot.CRI)
	assert.True(t, snapshot.CRI.PruneUnconfiguredEnvironments)
	assert.Equal(t, "unix:///tmp/cri.sock", snapshot.CRI.RuntimeEndpoint)
	assert.Equal(t, "config-test", snapshot.CRI.InstanceName)
	assert.Equal(t, "/var/lib/shell/empty", snapshot.CRI.EmptyDirRoot)

	shorter := snapshot.Environments["shorter"]
	assert.Equal(t, "Source checkout", shorter.Description)
	assert.Equal(t, "zsh", shorter.Shell)
	assert.Equal(t, 10*time.Second, shorter.Timeout)
	assert.Equal(t, "10s", shorter.TimeoutText)
	assert.Equal(t, 64, shorter.MaxOutputBytes)
	require.NotNil(t, shorter.Host.InheritEnv)
	assert.Empty(t, shorter.Host.InheritEnv)
	require.Len(t, shorter.Host.Env, 1)
	assert.Equal(t, "", shorter.Host.Env[0].Value)

	longer := snapshot.Environments["longer"]
	assert.Equal(t, "sh", longer.Shell)
	assert.Equal(t, 90*time.Second, longer.Timeout)
	assert.Equal(t, "90s", longer.TimeoutText)
	assert.Equal(t, 2048, longer.MaxOutputBytes)
	assert.True(t, longer.Prewarm)
	assert.Equal(t, 24*time.Hour, longer.CRI.Lifetime)
	assert.Equal(t, "unix:///tmp/cri.sock", longer.CRI.RuntimeEndpoint)
	assert.Equal(t, "config-test", longer.CRI.InstanceName)
	assert.Equal(t, "/var/lib/shell/empty", longer.CRI.EmptyDirRoot)

	inherited := snapshot.Environments["inherited"]
	assert.Equal(t, "zsh", inherited.Shell)
	assert.Equal(t, 60*time.Second, inherited.Timeout)
	assert.Equal(t, "60s", inherited.TimeoutText)
	assert.Equal(t, 1024, inherited.MaxOutputBytes)
	require.Len(t, inherited.Host.InheritEnv, 5)
}

func TestShellConfig_CRICleanupAndWorkloadDefaults(t *testing.T) {
	cleanup := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  cri:
    instanceName: retired
  environments:
    local: {runtime: host}
`)
	cleanupSnapshot, err := cleanup.Shell.Effective()
	require.NoError(t, err)
	require.NotNil(t, cleanupSnapshot.CRI)
	assert.Equal(t, "retired", cleanupSnapshot.CRI.InstanceName)
	assert.Equal(t, "unix:///run/cri-dockerd.sock", cleanupSnapshot.CRI.RuntimeEndpoint)
	assert.False(t, cleanupSnapshot.CRI.PruneUnconfiguredEnvironments)
	assert.Equal(t, "host", cleanupSnapshot.Environments["local"].Runtime)

	cfg := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
  default_environment: explicit
  environments:
    explicit:
      runtime: cri
      cri:
        image: test
        lifetime: "0"
        resources:
          limits: {cpu: "0", memory: 0}
        securityContext:
          runAsUser: 0
          runAsGroup: 0
          capabilities: {drop: []}
    inherited:
      runtime: cri
      cri: {image: test}
`)
	snapshot, err := cfg.Shell.Effective()
	require.NoError(t, err)
	explicit := snapshot.Environments["explicit"].CRI
	assert.Equal(t, int64(0), explicit.CPULimitMillis)
	assert.Equal(t, int64(0), explicit.MemoryLimitBytes)
	assert.Equal(t, time.Duration(0), explicit.Lifetime)
	require.NotNil(t, explicit.RunAsUser)
	require.NotNil(t, explicit.RunAsGroup)
	assert.Equal(t, int64(0), *explicit.RunAsUser)
	assert.Equal(t, int64(0), *explicit.RunAsGroup)
	require.NotNil(t, explicit.DropCapabilities)
	assert.Empty(t, explicit.DropCapabilities)

	inherited := snapshot.Environments["inherited"]
	assert.False(t, inherited.Prewarm)
	assert.Equal(t, int64(1000), inherited.CRI.CPULimitMillis)
	assert.Equal(t, int64(1<<30), inherited.CRI.MemoryLimitBytes)
	assert.Equal(t, "IfNotPresent", inherited.CRI.ImagePullPolicy)
	assert.Equal(t, "Error", inherited.CRI.ConflictPolicy)
	assert.Equal(t, ShellSeccompProfile{Type: "RuntimeDefault"}, inherited.CRI.SeccompProfile)
	assert.Equal(t, []string{"ALL"}, inherited.CRI.DropCapabilities)
}

func TestShellConfig_RejectInvalidConfig(t *testing.T) {
	const enabledPrefix = "tg_token: token\nshell:\n  enabled: true\n"
	cases := []struct {
		name string
		yaml string
		path string
	}{
		{"null enabled", "tg_token: token\nshell:\n  enabled: null\n", "shell.enabled"},
		{"old runtime", fmt.Sprintf("%s  runtime: host\n", enabledPrefix), "shell.runtime"},
		{"old host", fmt.Sprintf("%s  host: {}\n", enabledPrefix), "shell.host"},
		{"reference camel output key", fmt.Sprintf("%s  maxOutputBytes: 4096\n", enabledPrefix), "shell.maxoutputbytes"},
		{"misplaced global workload", fmt.Sprintf("%s  cri: {instanceName: test, image: PRIVATE_VALUE}\n  environments: {local: {runtime: host}}\n", enabledPrefix), "shell.cri.image"},
		{"global CRI alone", fmt.Sprintf("%s  cri: {instanceName: test}\n", enabledPrefix), "shell.environments"},
		{"global CRI null", fmt.Sprintf("%s  cri: null\n  environments: {local: {runtime: host}}\n", enabledPrefix), "shell.cri"},
		{"global CRI empty", fmt.Sprintf("%s  cri: {}\n  environments: {local: {runtime: host}}\n", enabledPrefix), "shell.cri"},
		{"explicit empty environments", fmt.Sprintf("%s  environments: {}\n", enabledPrefix), "shell.environments"},
		{"explicit null environments", fmt.Sprintf("%s  environments: null\n", enabledPrefix), "shell.environments"},
		{"explicit environments list", fmt.Sprintf("%s  environments: [host]\n", enabledPrefix), "shell.environments"},
		{"null instance name", fmt.Sprintf("%s  cri: {instanceName: null}\n  environments: {local: {runtime: host}}\n", enabledPrefix), "shell.cri.instanceName"},
		{"invalid instance name", fmt.Sprintf("%s  cri: {instanceName: -bad}\n  environments: {local: {runtime: host}}\n", enabledPrefix), "shell.cri.instanceName"},
		{"empty endpoint", fmt.Sprintf("%s  cri: {runtimeEndpoint: ''}\n  environments: {local: {runtime: host}}\n", enabledPrefix), "shell.cri.runtimeEndpoint"},
		{"invalid endpoint", fmt.Sprintf("%s  cri: {runtimeEndpoint: 'tcp://localhost:9000'}\n  environments: {local: {runtime: host}}\n", enabledPrefix), "shell.cri.runtimeEndpoint"},
		{"empty root", fmt.Sprintf("%s  cri: {emptyDirRoot: ''}\n  environments: {local: {runtime: host}}\n", enabledPrefix), "shell.cri.emptyDirRoot"},
		{"unclean root", fmt.Sprintf("%s  cri: {emptyDirRoot: /var/lib/../empty}\n  environments: {local: {runtime: host}}\n", enabledPrefix), "shell.cri.emptyDirRoot"},
		{"legacy boolean prune", fmt.Sprintf("%s  cri: {pruneUnconfiguredEnvironments: on}\n  environments: {local: {runtime: host}}\n", enabledPrefix), "shell.cri.pruneUnconfiguredEnvironments"},
		{"missing default", fmt.Sprintf("%s  environments: {local: {runtime: host}, other: {runtime: host}}\n", enabledPrefix), "shell.default_environment"},
		{"implicit default missing", fmt.Sprintf("%s  default_environment: other\n", enabledPrefix), "shell.default_environment"},
		{"explicit default missing", fmt.Sprintf("%s  default_environment: host\n  environments: {local: {runtime: host}}\n", enabledPrefix), "shell.default_environment"},
		{"empty default", fmt.Sprintf("%s  default_environment: ''\n", enabledPrefix), "shell.default_environment"},
		{"null default", fmt.Sprintf("%s  default_environment: null\n", enabledPrefix), "shell.default_environment"},
		{"numeric default", fmt.Sprintf("%s  default_environment: 123\n", enabledPrefix), "shell.default_environment"},
		{"invalid name whitespace", fmt.Sprintf("%s  environments: {' local': {runtime: host}}\n", enabledPrefix), "shell.environments"},
		{"invalid name suffix", fmt.Sprintf("%s  environments: {local-: {runtime: host}}\n", enabledPrefix), "shell.environments"},
		{"long name", fmt.Sprintf("%s  environments: {%s: {runtime: host}}\n", enabledPrefix, strings.Repeat("x", 64)), "shell.environments"},
		{"reserved name", fmt.Sprintf("%s  environments: {default: {runtime: host}}\n", enabledPrefix), "shell.environments"},
		{"empty name", fmt.Sprintf("%s  environments: {'': {runtime: host}}\n", enabledPrefix), "shell.environments"},
		{"host for CRI", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {host: {runtime: cri, cri: {image: test}}}\n", enabledPrefix), "shell.environments.host.runtime"},
		{"null environment", fmt.Sprintf("%s  environments: {local: null}\n", enabledPrefix), "shell.environments.local"},
		{"missing runtime", fmt.Sprintf("%s  environments: {local: {}}\n", enabledPrefix), "shell.environments.local.runtime"},
		{"empty runtime", fmt.Sprintf("%s  environments: {local: {runtime: ''}}\n", enabledPrefix), "shell.environments.local.runtime"},
		{"null runtime", fmt.Sprintf("%s  environments: {local: {runtime: null}}\n", enabledPrefix), "shell.environments.local.runtime"},
		{"non-string runtime", fmt.Sprintf("%s  environments: {local: {runtime: false}}\n", enabledPrefix), "shell.environments.local.runtime"},
		{"opposite block host", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri, host: {}, cri: {image: test}}}\n", enabledPrefix), "shell.environments.local.host"},
		{"opposite block CRI", fmt.Sprintf("%s  environments: {local: {runtime: host, cri: {}}}\n", enabledPrefix), "shell.environments.local.cri"},
		{"opposite null CRI", fmt.Sprintf("%s  environments: {local: {runtime: host, cri: null}}\n", enabledPrefix), "shell.environments.local.cri"},
		{"opposite null host", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri, host: null, cri: {image: test}}}\n", enabledPrefix), "shell.environments.local.host"},
		{"missing global CRI", fmt.Sprintf("%s  environments: {local: {runtime: cri, cri: {image: test}}}\n", enabledPrefix), "shell.environments.local.runtime"},
		{"missing workload", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri}}\n", enabledPrefix), "shell.environments.local.cri"},
		{"missing image", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri, cri: {}}}\n", enabledPrefix), "shell.environments.local.cri.image"},
		{"invalid image type", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri, cri: {image: true}}}\n", enabledPrefix), "shell.environments.local.cri.image"},
		{"misplaced endpoint", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri, cri: {image: test, runtimeEndpoint: PRIVATE_VALUE}}}\n", enabledPrefix), "shell.environments.local.cri.runtimeendpoint"},
		{"misplaced instance name", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri, cri: {image: test, instanceName: PRIVATE_VALUE}}}\n", enabledPrefix), "shell.environments.local.cri.instancename"},
		{"misplaced emptyDirRoot", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri, cri: {image: test, emptyDirRoot: PRIVATE_VALUE}}}\n", enabledPrefix), "shell.environments.local.cri.emptydirroot"},
		{"misplaced prune", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri, cri: {image: test, pruneUnconfiguredEnvironments: true}}}\n", enabledPrefix), "shell.environments.local.cri.pruneunconfiguredenvironments"},
		{"misplaced prewarm", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri, prewarm: true, cri: {image: test}}}\n", enabledPrefix), "shell.environments.local.prewarm"},
		{"invalid prewarm", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri, cri: {image: test, prewarm: 'true'}}}\n", enabledPrefix), "shell.environments.local.cri.prewarm"},
		{"invalid description", fmt.Sprintf("%s  environments: {local: {runtime: host, description: [host]}}\n", enabledPrefix), "shell.environments.local.description"},
		{"invalid host type", fmt.Sprintf("%s  environments: {local: {runtime: host, host: false}}\n", enabledPrefix), "shell.environments.local.host"},
		{"null host type", fmt.Sprintf("%s  environments: {local: {runtime: host, host: null}}\n", enabledPrefix), "shell.environments.local.host"},
		{"invalid unused entry", fmt.Sprintf("%s  default_environment: local\n  cri: {instanceName: test}\n  environments: {local: {runtime: host}, lazy: {runtime: cri, cri: {image: test, lifetime: bad}}}\n", enabledPrefix), "shell.environments.lazy.cri.lifetime"},
		{"invalid global shell overridden", fmt.Sprintf("%s  shell: ''\n  environments: {local: {runtime: host, shell: bash}}\n", enabledPrefix), "shell.shell"},
		{"invalid override shell", fmt.Sprintf("%s  shell: sh\n  environments: {local: {runtime: host, shell: ''}}\n", enabledPrefix), "shell.environments.local.shell"},
		{"invalid override timeout", fmt.Sprintf("%s  timeout: 30s\n  environments: {local: {runtime: host, timeout: 0s}}\n", enabledPrefix), "shell.environments.local.timeout"},
		{"invalid override limit", fmt.Sprintf("%s  max_output_bytes: 256\n  environments: {local: {runtime: host, max_output_bytes: 0}}\n", enabledPrefix), "shell.environments.local.max_output_bytes"},
		{"null override timeout", fmt.Sprintf("%s  environments: {local: {runtime: host, timeout: null}}\n", enabledPrefix), "shell.environments.local.timeout"},
		{"null list", fmt.Sprintf("%s  environments: {local: {runtime: host, host: {inheritEnv: null}}}\n", enabledPrefix), "shell.environments.local.host.inheritEnv"},
		{"fractional limit", fmt.Sprintf("%s  max_output_bytes: 12.5\n", enabledPrefix), "shell.max_output_bytes"},
		{"overflowing limit", fmt.Sprintf("%s  max_output_bytes: 18446744073709551615\n", enabledPrefix), "shell.max_output_bytes"},
		{"empty lifetime", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri, cri: {image: test, lifetime: ''}}}\n", enabledPrefix), "shell.environments.local.cri.lifetime"},
		{"empty conflict policy", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri, cri: {image: test, conflictPolicy: ''}}}\n", enabledPrefix), "shell.environments.local.cri.conflictPolicy"},
		{"empty pull policy", fmt.Sprintf("%s  cri: {instanceName: test}\n  environments: {local: {runtime: cri, cri: {image: test, imagePullPolicy: ''}}}\n", enabledPrefix), "shell.environments.local.cri.imagePullPolicy"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := shellLoad(t, tc.yaml)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.path)
			assert.NotContains(t, err.Error(), "PRIVATE_VALUE")
		})
	}
}

func TestShellConfig_DisabledNoOp(t *testing.T) {
	t.Run("loaded malformed disabled section ignored", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: false
  runtime: bogus
  max_output_bytes: notanint
  cri:
    runtimeEndpoint: [bad]
    lifetime: [bad]
  environments:
    bad: [bad]
`)
		require.NoError(t, err)
		require.NoError(t, cfg.validate())
		assert.Equal(t, DefaultShellConfig(), cfg.Shell)
		assert.False(t, cfg.Shell.Enabled)
		snapshot, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, "host", snapshot.DefaultEnvironment)
	})

	t.Run("raw malformed disabled section validation is no-op", func(t *testing.T) {
		cfg := enabledShellCRIForTest()
		cfg.Enabled = false
		cfg.DefaultEnvironment = "missing"
		cfg.Shell = "fish"
		cfg.Timeout = "not-a-duration"
		cfg.MaxOutputBytes = -1
		require.NoError(t, cfg.validate())
	})

	t.Run("disabled snapshot has no filesystem side effects", func(t *testing.T) {
		root := t.TempDir()
		emptyDirRoot := fmt.Sprintf("%s/does-not-exist", root)
		raw := DefaultShellConfig()
		raw.Enabled = false
		raw.CRI = &ShellGlobalCRIConfig{
			RuntimeEndpoint: "unix:///run/cri-dockerd.sock",
			EmptyDirRoot:    emptyDirRoot,
		}
		raw.Environments = map[string]ShellEnvironmentConfig{
			"local": {
				Runtime: "cri",
				CRI: ShellCRIConfig{
					Image:   "test",
					Volumes: []ShellVolume{{Name: "scratch", EmptyDir: &ShellEmptyDir{}}},
					VolumeMounts: []ShellVolumeMount{
						{Name: "scratch", MountPath: "/scratch"},
					},
				},
			},
		}
		snapshot, err := raw.Effective()
		require.NoError(t, err)
		assert.Equal(t, "local", snapshot.DefaultEnvironment)
		assert.DirExists(t, root)
		_, statErr := os.Stat(emptyDirRoot)
		assert.True(t, os.IsNotExist(statErr))
	})
}

func TestShellConfig_PresenceDetailsThroughProductionLoad(t *testing.T) {
	base := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
  environments:
    local:
      runtime: cri
      cri:
        image: test
`)
	baseSnapshot, err := base.Shell.Effective()
	require.NoError(t, err)
	baseCRI := baseSnapshot.Environments["local"].CRI
	assert.Equal(t, int64(1000), baseCRI.CPULimitMillis)
	assert.Equal(t, int64(1<<30), baseCRI.MemoryLimitBytes)
	assert.Equal(t, []string{"ALL"}, baseCRI.DropCapabilities)

	explicit := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
  environments:
    local:
      runtime: cri
      cri:
        image: test
        resources:
          limits:
            cpu: "0"
            memory: "0"
        securityContext:
          runAsUser: 0
          runAsGroup: 0
          capabilities:
            drop: []
`)
	explicitSnapshot, err := explicit.Shell.Effective()
	require.NoError(t, err)
	explicitCRI := explicitSnapshot.Environments["local"].CRI
	assert.Equal(t, int64(0), explicitCRI.CPULimitMillis)
	assert.Equal(t, int64(0), explicitCRI.MemoryLimitBytes)
	assert.NotNil(t, explicitCRI.DropCapabilities)
	assert.Empty(t, explicitCRI.DropCapabilities)
	require.NotNil(t, explicitCRI.RunAsUser)
	require.NotNil(t, explicitCRI.RunAsGroup)
	assert.Equal(t, int64(0), *explicitCRI.RunAsUser)
	assert.Equal(t, int64(0), *explicitCRI.RunAsGroup)

	emptyInherit := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  environments:
    host:
      runtime: host
      host:
        inheritEnv: []
        env: []
`)
	emptySnapshot, err := emptyInherit.Shell.Effective()
	require.NoError(t, err)
	assert.NotNil(t, emptySnapshot.Environments["host"].Host.InheritEnv)
	assert.Empty(t, emptySnapshot.Environments["host"].Host.InheritEnv)
	assert.NotNil(t, emptySnapshot.Environments["host"].Host.Env)
	assert.Empty(t, emptySnapshot.Environments["host"].Host.Env)

	emptyMaps := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
  environments:
    local:
      runtime: cri
      cri:
        image: test
        command: []
        args: []
        env: []
        resources: {}
        securityContext: {}
        volumes: []
        volumeMounts: []
`)
	emptyMapsSnapshot, err := emptyMaps.Shell.Effective()
	require.NoError(t, err)
	emptyMapsCRI := emptyMapsSnapshot.Environments["local"].CRI
	assert.Equal(t, baseCRI.CPULimitMillis, emptyMapsCRI.CPULimitMillis)
	assert.Equal(t, baseCRI.MemoryLimitBytes, emptyMapsCRI.MemoryLimitBytes)
	assert.Equal(t, baseCRI.SeccompProfile, emptyMapsCRI.SeccompProfile)
	assert.Equal(t, baseCRI.DropCapabilities, emptyMapsCRI.DropCapabilities)
	assert.NotNil(t, emptyMapsCRI.Command)
	assert.Empty(t, emptyMapsCRI.Command)
	assert.NotNil(t, emptyMapsCRI.Args)
	assert.Empty(t, emptyMapsCRI.Args)
	assert.NotNil(t, emptyMapsCRI.Volumes)
	assert.Empty(t, emptyMapsCRI.Volumes)
}

func TestShellConfig_Pass1RejectsExplicitEmptyStructuralBlocks(t *testing.T) {
	const base = "tg_token: token\nshell:\n  enabled: true\n"
	cases := []struct {
		name string
		yaml string
		path string
	}{
		{"empty environments", fmt.Sprintf("%s  environments: {}\n", base), "shell.environments"},
		{"null environments", fmt.Sprintf("%s  environments: null\n", base), "shell.environments"},
		{"empty global cri", fmt.Sprintf("%s  cri: {}\n  environments: {local: {runtime: host}}\n", base), "shell.cri"},
		{"null global cri", fmt.Sprintf("%s  cri: null\n  environments: {local: {runtime: host}}\n", base), "shell.cri"},
		{"opposite empty block", fmt.Sprintf("%s  environments: {local: {runtime: host, cri: {}}}\n", base), "shell.environments.local.cri"},
		{"opposite null block", fmt.Sprintf("%s  environments: {local: {runtime: host, cri: null}}\n", base), "shell.environments.local.cri"},
		{"global cri alone", fmt.Sprintf("%s  cri: {instanceName: test}\n", base), "shell.environments"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := shellLoadPass1Only(t, tc.yaml)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.path)
		})
	}
}

func TestShellConfig_GlobalCRIValidationAndEmptyDirRootUnion(t *testing.T) {
	globalCases := []struct {
		name string
		yaml string
		path string
	}{
		{
			name: "invalid endpoint omits value",
			yaml: `tg_token: token
shell:
  enabled: true
  cri:
    runtimeEndpoint: "unix:///run/SECRET_SENTINEL.sock?x=1"
  environments:
    local: {runtime: host}
`,
			path: "shell.cri.runtimeEndpoint",
		},
		{
			name: "invalid instance label",
			yaml: `tg_token: token
shell:
  enabled: true
  cri:
    instanceName: bad/name
  environments:
    local: {runtime: host}
`,
			path: "shell.cri.instanceName",
		},
		{
			name: "unclean empty dir root",
			yaml: `tg_token: token
shell:
  enabled: true
  cri:
    emptyDirRoot: /var/lib/../shell
  environments:
    local: {runtime: host}
`,
			path: "shell.cri.emptyDirRoot",
		},
		{
			name: "old global workload key",
			yaml: `tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
    lifetime: 1h
  environments:
    local: {runtime: host}
`,
			path: "shell.cri.lifetime",
		},
	}
	for _, tc := range globalCases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := shellLoad(t, tc.yaml)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.path)
			assert.NotContains(t, err.Error(), "SECRET_SENTINEL")
		})
	}

	t.Run("emptyDir volume requires global root", func(t *testing.T) {
		_, err := shellLoad(t, `tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
  environments:
    local:
      runtime: cri
      cri:
        image: test
        volumes:
          - name: scratch
            emptyDir: {}
        volumeMounts:
          - name: scratch
            mountPath: /scratch
`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.environments.local.cri.volumes[0].emptyDir")
		assert.Contains(t, err.Error(), "shell.cri.emptyDirRoot")
	})

	t.Run("implicit tmp requires global root", func(t *testing.T) {
		_, err := shellLoad(t, `tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
  environments:
    local:
      runtime: cri
      cri:
        image: test
        securityContext:
          readOnlyRootFilesystem: true
`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.environments.local.cri.securityContext.readOnlyRootFilesystem")
		assert.Contains(t, err.Error(), "shell.cri.emptyDirRoot")
	})

	t.Run("explicit tmp mount disables implicit requirement", func(t *testing.T) {
		root := t.TempDir()
		rootPath := fmt.Sprintf("%s/empty", root)
		cfg := shellMustLoad(t, fmt.Sprintf(`tg_token: token
shell:
  enabled: true
  cri:
    emptyDirRoot: %q
  environments:
    local:
      runtime: cri
      cri:
        image: test
        securityContext:
          readOnlyRootFilesystem: true
        volumes:
          - name: tmp
            hostPath:
              path: /srv/tmp
              type: Directory
        volumeMounts:
          - name: tmp
            mountPath: /tmp/
`, rootPath))
		snapshot, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, rootPath, snapshot.CRI.EmptyDirRoot)
		_, statErr := os.Stat(rootPath)
		assert.True(t, os.IsNotExist(statErr))
	})

	t.Run("root satisfies emptyDir and does not create directory", func(t *testing.T) {
		root := t.TempDir()
		rootPath := fmt.Sprintf("%s/empty-root", root)
		cfg := shellMustLoad(t, fmt.Sprintf(`tg_token: token
shell:
  enabled: true
  cri:
    emptyDirRoot: %q
  environments:
    local:
      runtime: cri
      cri:
        image: test
        securityContext:
          readOnlyRootFilesystem: true
        volumes:
          - name: scratch
            emptyDir: {}
        volumeMounts:
          - name: scratch
            mountPath: /scratch
`, rootPath))
		snapshot, err := cfg.Shell.Effective()
		require.NoError(t, err)
		assert.Equal(t, rootPath, snapshot.CRI.EmptyDirRoot)
		_, statErr := os.Stat(rootPath)
		assert.True(t, os.IsNotExist(statErr))
	})

	t.Run("unused CRI entry participates in validation", func(t *testing.T) {
		_, err := shellLoad(t, `tg_token: token
shell:
  enabled: true
  default_environment: local
  cri:
    instanceName: test
  environments:
    local:
      runtime: host
    lazy:
      runtime: cri
      cri:
        image: test
        securityContext:
          readOnlyRootFilesystem: true
`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.environments.lazy.cri.securityContext.readOnlyRootFilesystem")
		assert.Contains(t, err.Error(), "shell.cri.emptyDirRoot")
	})

	t.Run("reserved implicit tmp volume name rejected", func(t *testing.T) {
		_, err := shellLoad(t, `tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
    emptyDirRoot: /var/lib/tg-harness
  environments:
    local:
      runtime: cri
      cri:
        image: test
        volumes:
          - name: tg-harness-tmp
            emptyDir: {}
        volumeMounts:
          - name: tg-harness-tmp
            mountPath: /tmp
`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.environments.local.cri.volumes[0].name")
		assert.Contains(t, err.Error(), "reserved")
	})
}

func TestShellConfig_CommonValidation(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(*ShellConfig)
		wantErr string
	}{
		{name: "default cri config valid"},
		{name: "sh shell valid", mutate: func(c *ShellConfig) { c.Shell = "sh" }},
		{name: "zsh shell valid", mutate: func(c *ShellConfig) { c.Shell = "zsh" }},
		{name: "timeout 1m valid", mutate: func(c *ShellConfig) { c.Timeout = "1m" }},
		{name: "max output one valid", mutate: func(c *ShellConfig) { c.MaxOutputBytes = 1 }},
		{name: "invalid shell", mutate: func(c *ShellConfig) { c.Shell = "fish" }, wantErr: "shell.shell"},
		{name: "empty timeout", mutate: func(c *ShellConfig) { c.Timeout = "" }, wantErr: "shell.timeout"},
		{name: "malformed timeout", mutate: func(c *ShellConfig) { c.Timeout = "soon" }, wantErr: "shell.timeout"},
		{name: "zero timeout", mutate: func(c *ShellConfig) { c.Timeout = "0s" }, wantErr: "shell.timeout"},
		{name: "negative timeout", mutate: func(c *ShellConfig) { c.Timeout = "-1s" }, wantErr: "shell.timeout"},
		{name: "zero max output", mutate: func(c *ShellConfig) { c.MaxOutputBytes = 0 }, wantErr: "shell.max_output_bytes"},
		{name: "negative max output", mutate: func(c *ShellConfig) { c.MaxOutputBytes = -5 }, wantErr: "shell.max_output_bytes"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := enabledShellCRIForTest()
			if tc.mutate != nil {
				tc.mutate(&cfg)
			}
			err := cfg.validate()
			if tc.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantErr)
		})
	}
}

func TestShellConfig_HostValidation(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(*ShellEnvironmentConfig)
		wantErr string
	}{
		{name: "default host config valid"},
		{name: "relative workingDir valid", mutate: func(e *ShellEnvironmentConfig) { e.Host.WorkingDir = "scripts/run" }},
		{name: "empty workingDir valid", mutate: func(e *ShellEnvironmentConfig) { e.Host.WorkingDir = "" }},
		{name: "explicit empty inheritEnv valid", mutate: func(e *ShellEnvironmentConfig) { e.Host.InheritEnv = shellStringSlicePtrForTest() }},
		{name: "nil inheritEnv valid", mutate: func(e *ShellEnvironmentConfig) { e.Host.InheritEnv = nil }},
		{
			name: "inheritEnv empty entry rejected",
			mutate: func(e *ShellEnvironmentConfig) {
				e.Host.InheritEnv = shellStringSlicePtrForTest("PATH", "")
			},
			wantErr: "shell.environments.local.host.inheritEnv[1]",
		},
		{
			name: "inheritEnv equals rejected",
			mutate: func(e *ShellEnvironmentConfig) {
				e.Host.InheritEnv = shellStringSlicePtrForTest("A=B")
			},
			wantErr: "shell.environments.local.host.inheritEnv[0]",
		},
		{
			name: "inheritEnv duplicate rejected",
			mutate: func(e *ShellEnvironmentConfig) {
				e.Host.InheritEnv = shellStringSlicePtrForTest("PATH", "PATH")
			},
			wantErr: "shell.environments.local.host.inheritEnv[1]",
		},
		{
			name:    "env empty name rejected",
			mutate:  func(e *ShellEnvironmentConfig) { e.Host.Env = []ShellEnvVar{{Name: "", Value: "v"}} },
			wantErr: "shell.environments.local.host.env[0].name",
		},
		{
			name: "env NUL value rejected",
			mutate: func(e *ShellEnvironmentConfig) {
				e.Host.Env = []ShellEnvVar{{Name: "A", Value: "v\x00"}}
			},
			wantErr: "shell.environments.local.host.env[0].value",
		},
		{
			name: "env duplicate names rejected",
			mutate: func(e *ShellEnvironmentConfig) {
				e.Host.Env = []ShellEnvVar{{Name: "A", Value: "1"}, {Name: "A", Value: "2"}}
			},
			wantErr: "shell.environments.local.host.env[1].name",
		},
		{
			name:    "workingDir NUL rejected",
			mutate:  func(e *ShellEnvironmentConfig) { e.Host.WorkingDir = "/tmp/\x00work" },
			wantErr: "shell.environments.local.host.workingDir",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := enabledShellHostForTest()
			if tc.mutate != nil {
				shellTestMutateEnvironment(&cfg, tc.mutate)
			}
			err := cfg.validate()
			if tc.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantErr)
		})
	}
}

func TestShellConfig_CRIValidation(t *testing.T) {
	globalCases := []struct {
		name    string
		mutate  func(*ShellGlobalCRIConfig)
		wantErr string
	}{
		{name: "default global cri valid"},
		{name: "custom unix endpoint valid", mutate: func(g *ShellGlobalCRIConfig) { g.RuntimeEndpoint = "unix:///tmp/cri.sock" }},
		{name: "instance label valid", mutate: func(g *ShellGlobalCRIConfig) { g.InstanceName = "my-instance" }},
		{name: "unsupported scheme rejected", mutate: func(g *ShellGlobalCRIConfig) { g.RuntimeEndpoint = "http:///run/cri.sock" }, wantErr: "shell.cri.runtimeEndpoint"},
		{name: "endpoint query rejected", mutate: func(g *ShellGlobalCRIConfig) { g.RuntimeEndpoint = "unix:///run/cri.sock?x=1" }, wantErr: "shell.cri.runtimeEndpoint"},
		{name: "endpoint encoded NUL rejected", mutate: func(g *ShellGlobalCRIConfig) { g.RuntimeEndpoint = "unix:///run/%00cri.sock" }, wantErr: "shell.cri.runtimeEndpoint"},
		{name: "instanceName invalid char rejected", mutate: func(g *ShellGlobalCRIConfig) { g.InstanceName = "bad/name" }, wantErr: "shell.cri.instanceName"},
		{name: "instanceName leading dash rejected", mutate: func(g *ShellGlobalCRIConfig) { g.InstanceName = "-bot" }, wantErr: "shell.cri.instanceName"},
	}
	for _, tc := range globalCases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := enabledShellCRIForTest()
			if tc.mutate != nil {
				tc.mutate(cfg.CRI)
			}
			err := cfg.validate()
			if tc.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantErr)
		})
	}

	workloadCases := []struct {
		name    string
		mutate  func(*ShellCRIConfig)
		wantErr string
	}{
		{name: "default workload valid"},
		{name: "recreate conflict policy valid", mutate: func(c *ShellCRIConfig) { c.ConflictPolicy = "Recreate" }},
		{name: "always pull policy valid", mutate: func(c *ShellCRIConfig) { c.ImagePullPolicy = "Always" }},
		{name: "lifetime negative rejected", mutate: func(c *ShellCRIConfig) { c.Lifetime = "-1s" }, wantErr: "shell.environments.local.cri.lifetime"},
		{name: "lifetime malformed rejected", mutate: func(c *ShellCRIConfig) { c.Lifetime = "not-a-duration" }, wantErr: "shell.environments.local.cri.lifetime"},
		{name: "conflict policy invalid rejected", mutate: func(c *ShellCRIConfig) { c.ConflictPolicy = "Ignore" }, wantErr: "shell.environments.local.cri.conflictPolicy"},
		{name: "empty image rejected", mutate: func(c *ShellCRIConfig) { c.Image = "" }, wantErr: "shell.environments.local.cri.image"},
		{name: "image NUL rejected", mutate: func(c *ShellCRIConfig) { c.Image = "python\x00latest" }, wantErr: "shell.environments.local.cri.image"},
		{name: "pull policy invalid rejected", mutate: func(c *ShellCRIConfig) { c.ImagePullPolicy = "Sometimes" }, wantErr: "shell.environments.local.cri.imagePullPolicy"},
		{name: "command NUL rejected", mutate: func(c *ShellCRIConfig) { c.Command = []string{"sleep", "\x00"} }, wantErr: "shell.environments.local.cri.command[1]"},
		{name: "args NUL rejected", mutate: func(c *ShellCRIConfig) { c.Args = []string{"x\x00"} }, wantErr: "shell.environments.local.cri.args[0]"},
		{name: "relative workingDir rejected", mutate: func(c *ShellCRIConfig) { c.WorkingDir = "workspace" }, wantErr: "shell.environments.local.cri.workingDir"},
		{name: "cri env empty name rejected", mutate: func(c *ShellCRIConfig) { c.Env = []ShellEnvVar{{Name: "", Value: "v"}} }, wantErr: "shell.environments.local.cri.env[0].name"},
		{name: "cri env duplicate names rejected", mutate: func(c *ShellCRIConfig) {
			c.Env = []ShellEnvVar{{Name: "A", Value: "1"}, {Name: "A", Value: "2"}}
		}, wantErr: "shell.environments.local.cri.env[1].name"},
		{name: "cpu malformed rejected", mutate: func(c *ShellCRIConfig) { c.Resources.Limits.CPU = shellStringPtrForTest("enough") }, wantErr: "shell.environments.local.cri.resources.limits.cpu"},
		{name: "cpu negative rejected", mutate: func(c *ShellCRIConfig) { c.Resources.Limits.CPU = shellStringPtrForTest("-1") }, wantErr: "shell.environments.local.cri.resources.limits.cpu"},
		{name: "cpu below one milli rejected", mutate: func(c *ShellCRIConfig) { c.Resources.Limits.CPU = shellStringPtrForTest("1u") }, wantErr: "shell.environments.local.cri.resources.limits.cpu"},
		{name: "memory malformed rejected", mutate: func(c *ShellCRIConfig) { c.Resources.Limits.Memory = shellStringPtrForTest("lots") }, wantErr: "shell.environments.local.cri.resources.limits.memory"},
		{name: "memory below one byte rejected", mutate: func(c *ShellCRIConfig) { c.Resources.Limits.Memory = shellStringPtrForTest("1m") }, wantErr: "shell.environments.local.cri.resources.limits.memory"},
		{name: "negative runAsUser rejected", mutate: func(c *ShellCRIConfig) { c.SecurityContext.RunAsUser = shellInt64PtrForTest(-1) }, wantErr: "shell.environments.local.cri.securityContext.runAsUser"},
		{name: "runAsGroup without runAsUser rejected", mutate: func(c *ShellCRIConfig) { c.SecurityContext.RunAsGroup = shellInt64PtrForTest(1000) }, wantErr: "shell.environments.local.cri.securityContext.runAsGroup"},
		{name: "duplicate capability drop rejected", mutate: func(c *ShellCRIConfig) {
			c.SecurityContext.Capabilities.Drop = shellStringSlicePtrForTest("ALL", "ALL")
		}, wantErr: "shell.environments.local.cri.securityContext.capabilities.drop[1]"},
		{name: "volume missing source rejected", mutate: func(c *ShellCRIConfig) { c.Volumes = []ShellVolume{{Name: "data"}} }, wantErr: "shell.environments.local.cri.volumes[0] must configure hostPath or emptyDir"},
		{name: "volume invalid hostPath type rejected", mutate: func(c *ShellCRIConfig) {
			c.Volumes = []ShellVolume{{Name: "data", HostPath: ShellHostPath{Path: "/data", Type: "File"}}}
		}, wantErr: "shell.environments.local.cri.volumes[0].hostPath.type"},
		{name: "volume relative hostPath rejected", mutate: func(c *ShellCRIConfig) {
			c.Volumes = []ShellVolume{{Name: "data", HostPath: ShellHostPath{Path: "data", Type: "Directory"}}}
		}, wantErr: "shell.environments.local.cri.volumes[0].hostPath.path"},
		{name: "volume unclean hostPath rejected", mutate: func(c *ShellCRIConfig) {
			c.Volumes = []ShellVolume{{Name: "data", HostPath: ShellHostPath{Path: "/data/../other", Type: "Directory"}}}
		}, wantErr: "shell.environments.local.cri.volumes[0].hostPath.path"},
		{name: "mount unknown volume rejected", mutate: func(c *ShellCRIConfig) {
			c.Volumes = []ShellVolume{{Name: "data", HostPath: ShellHostPath{Path: "/data", Type: "Directory"}}}
			c.VolumeMounts = []ShellVolumeMount{{Name: "missing", MountPath: "/mnt"}}
		}, wantErr: "shell.environments.local.cri.volumeMounts[0].name"},
		{name: "mount relative mountPath rejected", mutate: func(c *ShellCRIConfig) {
			c.Volumes = []ShellVolume{{Name: "data", HostPath: ShellHostPath{Path: "/data", Type: "Directory"}}}
			c.VolumeMounts = []ShellVolumeMount{{Name: "data", MountPath: "mnt"}}
		}, wantErr: "shell.environments.local.cri.volumeMounts[0].mountPath"},
		{name: "duplicate mountPath rejected", mutate: func(c *ShellCRIConfig) {
			c.Volumes = []ShellVolume{{Name: "data", HostPath: ShellHostPath{Path: "/data", Type: "Directory"}}}
			c.VolumeMounts = []ShellVolumeMount{{Name: "data", MountPath: "/mnt"}, {Name: "data", MountPath: "/mnt"}}
		}, wantErr: "shell.environments.local.cri.volumeMounts[1].mountPath"},
	}
	for _, tc := range workloadCases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := enabledShellCRIForTest()
			if tc.mutate != nil {
				shellTestMutateEnvironment(&cfg, func(environment *ShellEnvironmentConfig) {
					tc.mutate(&environment.CRI)
				})
			}
			err := cfg.validate()
			if tc.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantErr)
		})
	}
}

func TestShellConfig_SeccompProfileDecodeValidationAndEffective(t *testing.T) {
	valid := []struct {
		name string
		cri  string
		want ShellSeccompProfile
	}{
		{
			name: "explicit runtime default",
			cri:  "        securityContext:\n          seccompProfile:\n            type: RuntimeDefault\n",
			want: ShellSeccompProfile{Type: "RuntimeDefault"},
		},
		{
			name: "localhost absolute profile",
			cri:  "        securityContext:\n          seccompProfile:\n            type: Localhost\n            localhostProfile: /etc/seccomp/shell.json\n",
			want: ShellSeccompProfile{Type: "Localhost", LocalhostProfile: "/etc/seccomp/shell.json"},
		},
		{
			name: "unconfined",
			cri:  "        securityContext:\n          seccompProfile:\n            type: Unconfined\n",
			want: ShellSeccompProfile{Type: "Unconfined"},
		},
	}
	for _, tc := range valid {
		t.Run(tc.name, func(t *testing.T) {
			cfg := shellMustLoad(t, fmt.Sprintf(`tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
  environments:
    local:
      runtime: cri
      cri:
        image: test
%s`, tc.cri))
			snapshot, err := cfg.Shell.Effective()
			require.NoError(t, err)
			assert.Equal(t, tc.want, snapshot.Environments["local"].CRI.SeccompProfile)
		})
	}

	invalid := []struct {
		name string
		cri  string
		path string
	}{
		{
			name: "unknown type",
			cri:  "        securityContext:\n          seccompProfile:\n            type: Other\n",
			path: "shell.environments.local.cri.securityContext.seccompProfile.type",
		},
		{
			name: "localhost needs path",
			cri:  "        securityContext:\n          seccompProfile:\n            type: Localhost\n",
			path: "shell.environments.local.cri.securityContext.seccompProfile.localhostProfile",
		},
		{
			name: "localhost relative path",
			cri:  "        securityContext:\n          seccompProfile:\n            type: Localhost\n            localhostProfile: profiles/seccomp.json\n",
			path: "shell.environments.local.cri.securityContext.seccompProfile.localhostProfile",
		},
		{
			name: "localhost unclean path",
			cri:  "        securityContext:\n          seccompProfile:\n            type: Localhost\n            localhostProfile: /etc/security/../seccomp.json\n",
			path: "shell.environments.local.cri.securityContext.seccompProfile.localhostProfile",
		},
		{
			name: "extraneous path",
			cri:  "        securityContext:\n          seccompProfile:\n            type: RuntimeDefault\n            localhostProfile: /etc/security/seccomp.json\n",
			path: "shell.environments.local.cri.securityContext.seccompProfile.localhostProfile",
		},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			_, err := shellLoad(t, fmt.Sprintf(`tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
  environments:
    local:
      runtime: cri
      cri:
        image: test
%s`, tc.cri))
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.path)
		})
	}
}

func TestShellConfig_EmptyDirAndHostPathDecode(t *testing.T) {
	cfg := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
    emptyDirRoot: /var/lib/tg-harness/shell
  environments:
    local:
      runtime: cri
      cri:
        image: python:3.13-slim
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
	snapshot, err := cfg.Shell.Effective()
	require.NoError(t, err)
	local := snapshot.Environments["local"]
	assert.Equal(t, "/var/lib/tg-harness/shell", local.CRI.EmptyDirRoot)
	require.Len(t, local.CRI.Volumes, 2)
	require.NotNil(t, local.CRI.Volumes[0].EmptyDir)
	assert.Nil(t, local.CRI.Volumes[1].EmptyDir)
	assert.Equal(t, "/srv/data", local.CRI.Volumes[1].HostPath.Path)
	require.Len(t, local.CRI.VolumeMounts, 2)
	assert.True(t, local.CRI.VolumeMounts[1].ReadOnly)

	invalid := []struct {
		name string
		cri  string
		path string
	}{
		{
			name: "emptyDir options rejected",
			cri: `        volumes:
          - name: scratch
            emptyDir:
              medium: Memory
`,
			path: "shell.environments.local.cri.volumes[0].emptyDir.medium",
		},
		{
			name: "emptyDir non-mapping rejected",
			cri: `        volumes:
          - name: scratch
            emptyDir: yes
`,
			path: "shell.environments.local.cri.volumes[0].emptyDir",
		},
		{
			name: "null emptyDir rejected",
			cri: `        volumes:
          - name: scratch
            emptyDir: null
`,
			path: "shell.environments.local.cri.volumes[0].emptyDir",
		},
		{
			name: "both sources rejected",
			cri: `        volumes:
          - name: scratch
            hostPath: {}
            emptyDir: {}
`,
			path: "shell.environments.local.cri.volumes[0]",
		},
		{
			name: "unknown volume key rejected",
			cri: `        volumes:
          - name: scratch
            emptyDir: {}
            extra: value
`,
			path: "shell.environments.local.cri.volumes[0].extra",
		},
		{
			name: "unknown mount key rejected",
			cri: `        volumeMounts:
          - name: data
            mountPath: /data
            mode: rw
`,
			path: "shell.environments.local.cri.volumeMounts[0].mode",
		},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			_, err := shellLoad(t, fmt.Sprintf(`tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
    emptyDirRoot: /var/lib/tg-harness/shell
  environments:
    local:
      runtime: cri
      cri:
        image: python:3.13-slim
%s`, tc.cri))
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.path)
		})
	}
}

func TestShellConfig_SecurityIDDecodeAndValidation(t *testing.T) {
	invalid := []struct {
		name string
		yaml string
		key  string
	}{
		{
			name: "fractional runAsUser",
			yaml: enabledCRIYAML("        securityContext:\n          runAsUser: -0.5\n"),
			key:  "shell.environments.local.cri.securityContext.runAsUser",
		},
		{
			name: "int64 overflow runAsUser",
			yaml: enabledCRIYAML("        securityContext:\n          runAsUser: 9223372036854775808\n"),
			key:  "shell.environments.local.cri.securityContext.runAsUser",
		},
		{
			name: "string runAsUser",
			yaml: enabledCRIYAML("        securityContext:\n          runAsUser: not-a-number\n"),
			key:  "shell.environments.local.cri.securityContext.runAsUser",
		},
		{
			name: "boolean runAsUser",
			yaml: enabledCRIYAML("        securityContext:\n          runAsUser: true\n"),
			key:  "shell.environments.local.cri.securityContext.runAsUser",
		},
		{
			name: "fractional runAsGroup",
			yaml: enabledCRIYAML("        securityContext:\n          runAsUser: 1000\n          runAsGroup: 0.5\n"),
			key:  "shell.environments.local.cri.securityContext.runAsGroup",
		},
	}
	for _, tc := range invalid {
		t.Run(tc.name, func(t *testing.T) {
			_, err := shellLoad(t, tc.yaml)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.key)
			assert.Contains(t, strings.ToLower(err.Error()), "integer")
		})
	}

	cfg := shellMustLoad(t, enabledCRIYAML("        securityContext:\n          runAsUser: 0\n          runAsGroup: 0\n"))
	snapshot, err := cfg.Shell.Effective()
	require.NoError(t, err)
	runAsUser := snapshot.Environments["local"].CRI.RunAsUser
	runAsGroup := snapshot.Environments["local"].CRI.RunAsGroup
	require.NotNil(t, runAsUser)
	require.NotNil(t, runAsGroup)
	assert.Equal(t, int64(0), *runAsUser)
	assert.Equal(t, int64(0), *runAsGroup)
}

func enabledCRIYAML(criExtra string) string {
	return fmt.Sprintf(`tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
  environments:
    local:
      runtime: cri
      cri:
        image: python:3.13-slim
%s`, criExtra)
}

func TestShellConfig_QuantityOverflow(t *testing.T) {
	for _, tc := range []struct {
		name string
		cpu  bool
	}{
		{name: "cpu overflow", cpu: true},
		{name: "memory overflow", cpu: false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := enabledShellCRIForTest()
			shellTestMutateEnvironment(&cfg, func(environment *ShellEnvironmentConfig) {
				if tc.cpu {
					environment.CRI.Resources.Limits.CPU = shellStringPtrForTest("10Ei")
				} else {
					environment.CRI.Resources.Limits.Memory = shellStringPtrForTest("10Ei")
				}
			})
			key := "shell.environments.local.cri.resources.limits.cpu"
			if !tc.cpu {
				key = "shell.environments.local.cri.resources.limits.memory"
			}
			err := cfg.validate()
			require.Error(t, err)
			assert.Contains(t, err.Error(), key)
			assert.Contains(t, err.Error(), "out of range")
			assert.Contains(t, err.Error(), "signed 64-bit")
			_, err = cfg.Effective()
			require.Error(t, err)
			assert.Contains(t, err.Error(), key)
			assert.Contains(t, err.Error(), "out of range")
		})
	}
}

func TestShellConfig_ProductionLoadQuantityOverflow(t *testing.T) {
	cfg, err := loadWorkerYAMLErr(t, enabledCRIYAML("        resources:\n          limits:\n            cpu: \"10Ei\"\n            memory: \"10Ei\"\n"))
	require.NoError(t, err)
	err = cfg.validate()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "shell.environments.local.cri.resources.limits.cpu")
	assert.Contains(t, err.Error(), "out of range")
	_, err = cfg.Shell.Effective()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "shell.environments.local.cri.resources.limits.cpu")
	assert.Contains(t, err.Error(), "out of range")
}

func TestShellConfig_EffectiveErrorsAndSnapshotCloning(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*ShellConfig)
		want   string
	}{
		{
			name: "invalid timeout",
			mutate: func(c *ShellConfig) {
				c.Timeout = "bad"
			},
			want: "shell.timeout",
		},
		{
			name: "invalid environment timeout",
			mutate: func(c *ShellConfig) {
				shellTestMutateEnvironment(c, func(environment *ShellEnvironmentConfig) {
					environment.Timeout = "bad"
				})
			},
			want: "shell.environments.local.timeout",
		},
		{
			name: "invalid lifetime",
			mutate: func(c *ShellConfig) {
				shellTestMutateEnvironment(c, func(environment *ShellEnvironmentConfig) {
					environment.CRI.Lifetime = "bad"
				})
			},
			want: "shell.environments.local.cri.lifetime",
		},
		{
			name: "invalid cpu",
			mutate: func(c *ShellConfig) {
				shellTestMutateEnvironment(c, func(environment *ShellEnvironmentConfig) {
					environment.CRI.Resources.Limits.CPU = shellStringPtrForTest("bad")
				})
			},
			want: "shell.environments.local.cri.resources.limits.cpu",
		},
		{
			name: "invalid memory",
			mutate: func(c *ShellConfig) {
				shellTestMutateEnvironment(c, func(environment *ShellEnvironmentConfig) {
					environment.CRI.Resources.Limits.Memory = shellStringPtrForTest("bad")
				})
			},
			want: "shell.environments.local.cri.resources.limits.memory",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := enabledShellCRIForTest()
			tc.mutate(&cfg)
			_, err := cfg.Effective()
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.want)
		})
	}

	t.Run("snapshot clones slices pointers and volumes", func(t *testing.T) {
		raw := DefaultShellConfig()
		raw.Enabled = true
		raw.CRI = &ShellGlobalCRIConfig{
			RuntimeEndpoint: "unix:///run/cri-dockerd.sock",
			EmptyDirRoot:    "/var/lib/tg-harness",
		}
		drop := []string{"ALL"}
		runAsUser := int64(1000)
		emptyDir := &ShellEmptyDir{}
		sharedEnv := []ShellEnvVar{{Name: "A", Value: "1"}}
		raw.Environments = map[string]ShellEnvironmentConfig{
			"one": {
				Runtime: "cri",
				Host:    ShellHostConfig{InheritEnv: shellStringSlicePtrForTest("PATH"), Env: sharedEnv},
				CRI: ShellCRIConfig{
					Image:        "test",
					Command:      []string{"sleep"},
					Args:         []string{"infinity"},
					Env:          sharedEnv,
					Volumes:      []ShellVolume{{Name: "scratch", EmptyDir: emptyDir}},
					VolumeMounts: []ShellVolumeMount{{Name: "scratch", MountPath: "/scratch"}},
					SecurityContext: ShellSecurityContextConfig{
						RunAsUser:    &runAsUser,
						Capabilities: ShellCapabilitiesConfig{Drop: &drop},
					},
				},
			},
			"two": {Runtime: "host", Host: ShellHostConfig{Env: sharedEnv}},
		}
		raw.DefaultEnvironment = "one"
		snapshot, err := raw.Effective()
		require.NoError(t, err)
		one := snapshot.Environments["one"]
		two := snapshot.Environments["two"]
		require.NotNil(t, one.CRI.Volumes[0].EmptyDir)
		assert.NotSame(t, &runAsUser, one.CRI.RunAsUser)

		second, err := raw.Effective()
		require.NoError(t, err)
		copied := second.Environments["one"]
		assert.Equal(t, one, copied)
		copied.Host.InheritEnv[0] = "MUTATED"
		copied.Host.Env[0].Value = "mutated"
		copied.CRI.Command[0] = "mutated"
		copied.CRI.Args[0] = "mutated"
		copied.CRI.Env[0].Value = "mutated"
		copied.CRI.Volumes[0].Name = "mutated"
		assert.Equal(t, "scratch", one.CRI.Volumes[0].Name)
		copied.CRI.VolumeMounts[0].MountPath = "/mutated"
		copied.CRI.DropCapabilities[0] = "MUTATED"
		*copied.CRI.RunAsUser = 7
		assert.Equal(t, "PATH", snapshot.Environments["one"].Host.InheritEnv[0])
		assert.Equal(t, "1", snapshot.Environments["one"].Host.Env[0].Value)
		assert.Equal(t, "sleep", snapshot.Environments["one"].CRI.Command[0])
		assert.Equal(t, "infinity", snapshot.Environments["one"].CRI.Args[0])
		assert.Equal(t, "1", snapshot.Environments["one"].CRI.Env[0].Value)
		assert.Equal(t, "/scratch", snapshot.Environments["one"].CRI.VolumeMounts[0].MountPath)
		assert.Equal(t, []string{"ALL"}, snapshot.Environments["one"].CRI.DropCapabilities)
		assert.Equal(t, int64(1000), *snapshot.Environments["one"].CRI.RunAsUser)
		assert.Equal(t, "1", two.Host.Env[0].Value)
		assert.Equal(t, "1", sharedEnv[0].Value)
		snapshot.CRI.RuntimeEndpoint = "unix:///mutated.sock"
		assert.Equal(t, "unix:///run/cri-dockerd.sock", raw.CRI.RuntimeEndpoint)
	})

	t.Run("effective missing global cri errors", func(t *testing.T) {
		raw := DefaultShellConfig()
		raw.Enabled = true
		raw.Environments = map[string]ShellEnvironmentConfig{
			"local": {Runtime: "cri", CRI: ShellCRIConfig{Image: "test"}},
		}
		_, err := raw.Effective()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.environments.local.runtime")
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
		shellTestMutateEnvironment(&cfg.Shell, func(environment *ShellEnvironmentConfig) {
			environment.CRI.Image = ""
		})
		err := cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.environments.local.cri.image")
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
		malformed := enabledShellCRIForTest()
		malformed.Enabled = false
		malformed.DefaultEnvironment = "missing"
		malformed.Shell = "fish"
		malformed.Timeout = "not-a-duration"
		malformed.MaxOutputBytes = -1
		cfg.Shell = malformed
		require.NoError(t, cfg.validate())
	})

	t.Run("production yaml enabled invalid fails validation", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, enabledCRIYAML(""))
		require.NoError(t, err)
		shellTestMutateEnvironment(&cfg.Shell, func(environment *ShellEnvironmentConfig) {
			environment.CRI.Image = ""
		})
		err = cfg.validate()
		require.Error(t, err)
		assert.Contains(t, err.Error(), "shell.environments.local.cri.image")
	})
}

func TestShellConfig_GetShellConfigAccessor(t *testing.T) {
	cfg := &Config{Shell: DefaultShellConfig()}
	getter := cfg.GetShellConfig()
	assert.Same(t, &cfg.Shell, getter)
	cfg.Shell = enabledShellCRIForTest()
	assert.True(t, getter.Enabled)
	assert.Equal(t, "python:3.13-slim", getter.Environments["local"].CRI.Image)
}

func TestShellConfig_NoUnderscoreEnvBindings(t *testing.T) {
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
		t.Setenv("TG_BOT_SHELL_ENVIRONMENTS_DEV_CRI_IMAGE", "evil/image:latest")
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
  environments:
    dev:
      runtime: cri
      cri:
        image: python:3.13-slim
`)
		require.NoError(t, err)
		require.NoError(t, cfg.validate())
		require.True(t, cfg.Shell.Enabled)
		assert.Equal(t, "python:3.13-slim", cfg.Shell.Environments["dev"].CRI.Image)
	})
}

func TestShellConfig_MountPathSemantics(t *testing.T) {
	cfg := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
  environments:
    local:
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
	snapshot, err := cfg.Shell.Effective()
	require.NoError(t, err)
	want := []ShellVolumeMount{
		{Name: "workspace", MountPath: "/workspace", ReadOnly: false},
		{Name: "workspace", MountPath: "/workspace/nested", ReadOnly: false},
		{Name: "workspace", MountPath: "/workspace/../other", ReadOnly: false},
	}
	assert.Equal(t, want, snapshot.Environments["local"].CRI.VolumeMounts)
}

func TestShellConfig_EmptyEnvValueAndOverride(t *testing.T) {
	cfg := shellMustLoad(t, `tg_token: token
shell:
  enabled: true
  default_environment: host
  cri:
    instanceName: test
  environments:
    host:
      runtime: host
      host:
        inheritEnv: [PATH]
        env:
          - name: PATH
            value: /custom/bin
          - name: EMPTY_VALUE
            value: ""
    container:
      runtime: cri
      cri:
        image: python:3.13-slim
        env:
          - name: EMPTY_VALUE
            value: ""
`)
	snapshot, err := cfg.Shell.Effective()
	require.NoError(t, err)
	host := snapshot.Environments["host"]
	assert.Equal(t, []string{"PATH"}, host.Host.InheritEnv)
	assert.Equal(t, []ShellEnvVar{
		{Name: "PATH", Value: "/custom/bin"},
		{Name: "EMPTY_VALUE", Value: ""},
	}, host.Host.Env)
	assert.Equal(t, []ShellEnvVar{{Name: "EMPTY_VALUE", Value: ""}}, snapshot.Environments["container"].CRI.Env)
}

func TestShellConfig_SecurityIDDecodeRejectsIntegralFloats(t *testing.T) {
	cases := []struct {
		name  string
		field string
		value string
	}{
		{name: "runAsUser integral float", field: "runAsUser", value: "1000.0"},
		{name: "runAsUser zero float", field: "runAsUser", value: "0.0"},
		{name: "runAsGroup integral float", field: "runAsGroup", value: "1000.0"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := shellLoad(t, fmt.Sprintf(`tg_token: token
shell:
  enabled: true
  cri:
    instanceName: test
  environments:
    local:
      runtime: cri
      cri:
        image: python:3.13-slim
        securityContext:
          %s: %s
`, tc.field, tc.value))
			require.Error(t, err)
			assert.Contains(t, err.Error(), fmt.Sprintf("shell.environments.local.cri.securityContext.%s", tc.field))
			assert.Contains(t, strings.ToLower(err.Error()), "integer")
		})
	}
}

func TestConfigString_OmitsShell(t *testing.T) {
	cfg, err := loadWorkerYAMLErr(t, `tg_token: test-token
shell:
  enabled: true
  default_environment: local
  cri:
    instanceName: test
  environments:
    local:
      runtime: cri
      cri:
        image: python:3.13-slim
        env:
          - name: SHELL_ENV_SENTINEL
            value: shell-env-sentinel-value
    host:
      runtime: host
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
