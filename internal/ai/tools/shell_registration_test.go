package tools

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools/parallel"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/spf13/cobra"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

var shellRegistrationToolNames = []string{"execute_command", "shell_info"}

func setShellRegistrationConfig(t *testing.T, cfg *config.Config) {
	t.Helper()
	prev := config.GetConfig()
	config.SetConfig(cfg)
	t.Cleanup(func() { config.SetConfig(prev) })
}

func loadShellRegistrationConfig(t *testing.T, yamlContent string) *config.Config {
	t.Helper()
	prev := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(prev) })
	configFile := filepath.Join(t.TempDir(), "config.yaml")
	require.NoError(t, os.WriteFile(configFile, []byte(yamlContent), 0o600))
	cmd := &cobra.Command{}
	config.SetFlags(cmd)
	require.NoError(t, cmd.PersistentFlags().Set("config", configFile))
	cfg, err := config.InitConfig(cmd)
	require.NoError(t, err)
	return cfg
}

func clearShellRegistrations(t *testing.T) {
	t.Helper()
	registry := GetLangChainToolRegistry()
	for _, name := range shellRegistrationToolNames {
		prior, priorErr := registry.GetTool(name)
		if priorErr == nil {
			require.NoError(t, registry.RemoveTool(name))
		}
		t.Cleanup(func() {
			if priorErr == nil {
				assert.NoError(t, registry.RegisterTool(prior))
				return
			}
			_ = registry.RemoveTool(name)
		})
	}
}

func shellRegistrationCaptureLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, logs := observer.New(zapcore.DebugLevel)
	logger := logging.GetLogger()
	original := logger.SugaredLogger
	logger.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { logger.SugaredLogger = original })
	return logs
}

func shellRegistrationLogHasStartup(logs *observer.ObservedLogs) bool {
	return shellRegistrationLogHasFields(logs, "startup", "failed")
}

func shellRegistrationLogHasFields(logs *observer.ObservedLogs, stage, outcome string) bool {
	for _, entry := range logs.All() {
		fields := entry.ContextMap()
		if fmt.Sprint(fields["component"]) == "shell" &&
			fmt.Sprint(fields["stage"]) == stage &&
			fmt.Sprint(fields["outcome"]) == outcome {
			return true
		}
	}
	return false
}

func shellRegistrationStartupFailureEntries(logs *observer.ObservedLogs) []observer.LoggedEntry {
	entries := make([]observer.LoggedEntry, 0)
	for _, entry := range logs.All() {
		fields := entry.ContextMap()
		if fmt.Sprint(fields["component"]) == "shell" &&
			fmt.Sprint(fields["stage"]) == "startup" &&
			fmt.Sprint(fields["outcome"]) == "failed" {
			entries = append(entries, entry)
		}
	}
	return entries
}

func TestShellRegistrationDisabled(t *testing.T) {
	malformed := config.DefaultShellConfig()
	malformed.Enabled = false
	malformed.DefaultEnvironment = "missing"
	malformed.Shell = "fish"
	malformed.Timeout = "not-a-duration"
	malformed.MaxOutputBytes = -9
	badInherit := []string{""}
	malformed.CRI = &config.ShellGlobalCRIConfig{
		RuntimeEndpoint: "not-a-unix-url",
		InstanceName:    "invalid instance name!",
		EmptyDirRoot:    "relative-root",
	}
	malformed.Environments = map[string]config.ShellEnvironmentConfig{
		"bad": {
			Runtime: "unsupported-runtime",
			Host: config.ShellHostConfig{
				WorkingDir: "bad\x00dir",
				InheritEnv: &badInherit,
			},
			CRI: config.ShellCRIConfig{
				Lifetime:        "not-a-lifetime",
				ConflictPolicy:  "UnknownPolicy",
				ImagePullPolicy: "Sometimes",
				WorkingDir:      "relative-container-dir",
				VolumeMounts: []config.ShellVolumeMount{
					{Name: "missing-volume", MountPath: "relative-mount"},
				},
			},
		},
	}

	disabledHost := malformed
	disabledCRI := malformed

	cases := []struct {
		name string
		cfg  *config.Config
	}{
		{
			name: "zero shell section",
			cfg:  &config.Config{},
		},
		{
			name: "disabled with malformed fields ignored",
			cfg:  &config.Config{Shell: malformed},
		},
		{
			name: "disabled host mode with malformed fields ignored",
			cfg:  &config.Config{Shell: disabledHost},
		},
		{
			name: "disabled cri mode with malformed fields ignored",
			cfg:  &config.Config{Shell: disabledCRI},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			clearShellRegistrations(t)
			isolateBotIDProvider(t)
			setShellRegistrationConfig(t, tc.cfg)
			logs := shellRegistrationCaptureLogs(t)

			executor, err := NewToolExecutor(newMockRepository())
			require.NoError(t, err, "disabled shell configuration must construct successfully")
			t.Cleanup(func() { _ = executor.Close() })

			assert.Nil(t, executor.shellCloser, "disabled shell must not store a closer")
			listed := executor.ListTools()
			schemaList := schemaNames(executor.GetToolSchemas())
			filteredNames := schemaNames(executor.GetFilteredToolSchemas())
			for _, name := range shellRegistrationToolNames {
				assert.NotContains(t, listed, name)
				assert.NotContains(t, schemaList, name)
				assert.NotContains(t, filteredNames, name)
				_, getErr := executor.GetTool(name)
				assert.ErrorIs(t, getErr, ErrToolNotFound)
			}
			assert.False(t, shellRegistrationLogHasStartup(logs), "disabled shell must not start or probe")
			for _, entry := range logs.All() {
				assert.NotContains(t, entry.Message, "retire the external MCP shell server")
				assert.NotContains(t, entry.Message, "shell startup check")
			}

			// Enabling after executor construction requires a restart; it must
			// not lazily register shell tools on the existing executor.
			tc.cfg.Shell.Enabled = true
			assert.NotContains(t, executor.ListTools(), "execute_command")
			assert.NotContains(t, executor.ListTools(), "shell_info")
		})
	}
}

func TestShellRegistrationEnabledHost(t *testing.T) {
	clearShellRegistrations(t)
	isolateBotIDProvider(t)
	workingDir := t.TempDir()
	raw := config.DefaultShellConfig()
	raw.Enabled = true
	raw.Shell = "sh"
	raw.Timeout = "10s"
	raw.MaxOutputBytes = 4096
	raw.Environments = map[string]config.ShellEnvironmentConfig{
		"host": {
			Runtime: "host",
			Host:    config.ShellHostConfig{WorkingDir: workingDir},
		},
	}
	setShellRegistrationConfig(t, &config.Config{Shell: raw})
	logs := shellRegistrationCaptureLogs(t)

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	require.NotNil(t, executor.shellCloser, "enabled shell must store its closer")
	listed := executor.ListTools()
	schemaList := schemaNames(executor.GetToolSchemas())
	filteredNames := schemaNames(executor.GetFilteredToolSchemas())
	for _, name := range shellRegistrationToolNames {
		assert.Contains(t, listed, name)
		assert.Contains(t, schemaList, name)
		assert.Contains(t, filteredNames, name)
		assert.Equal(t, 1, countShellRegistrationName(listed, name))
		assert.False(t, parallel.Matches(name))
		assert.NotContains(t, parallel.Substrings, name)

		registered, getErr := executor.GetTool(name)
		require.NoError(t, getErr)
		assert.Equal(t, name, registered.Name())
		assert.NotEmpty(t, registered.Description())
		assert.False(t, registered.HasRequestScopedState())

		schema := registered.GetOpenAISchema()
		require.NotNil(t, schema.Function)
		assert.Equal(t, "function", schema.Type)
		assert.Equal(t, name, schema.Function.Name)
		assert.Equal(t, registered.Description(), schema.Function.Description)
		params, ok := schema.Function.Parameters.(map[string]any)
		require.True(t, ok)
		assert.Equal(t, "object", params["type"])
		properties, ok := params["properties"].(map[string]any)
		require.True(t, ok)
		assert.Equal(t, false, params["additionalProperties"])
		if name == "execute_command" {
			assert.Len(t, properties, 5)
			assert.Contains(t, properties, "environment")
			assert.Equal(t, []string{"command"}, params["required"])
		} else {
			assert.Len(t, properties, 1)
			assert.Contains(t, properties, "environment")
		}
	}

	overviewResult, err := executor.ProcessToolCall(t.Context(), llms.ToolCall{
		ID:   "shell_info_overview",
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      "shell_info",
			Arguments: "{}",
		},
	})
	require.NoError(t, err)
	overviewMap, ok := overviewResult.(map[string]any)
	require.True(t, ok, "shell_info overview must decode to a JSON object")
	assert.Equal(t, "host", overviewMap["default_environment"])
	environments, ok := overviewMap["environments"].(map[string]any)
	require.True(t, ok)
	hostSummary, ok := environments["host"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "host", hostSummary["runtime"])
	assert.Equal(t, "sh", hostSummary["shell"])
	assert.Equal(t, workingDir, hostSummary["working_dir"])

	infoResult, err := executor.ProcessToolCall(t.Context(), llms.ToolCall{
		ID:   "shell_info",
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      "shell_info",
			Arguments: `{"environment":"default"}`,
		},
	})
	require.NoError(t, err)
	infoMap, ok := infoResult.(map[string]any)
	require.True(t, ok, "shell_info result must decode to a JSON object")
	assert.Len(t, infoMap, 6)
	assert.Equal(t, "host", infoMap["environment"])
	assert.Equal(t, "host", infoMap["runtime"])
	assert.Equal(t, "sh", infoMap["shell"])
	assert.Equal(t, "10s", infoMap["timeout"])
	assert.Equal(t, json.Number("4096"), infoMap["max_output_bytes"])
	assert.Equal(t, workingDir, infoMap["working_dir"])

	executeResult, err := executor.ProcessToolCall(t.Context(), llms.ToolCall{
		ID:   "execute_command",
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      "execute_command",
			Arguments: `{"command":"printf shell-ok"}`,
		},
	})
	require.NoError(t, err)
	executeMap, ok := executeResult.(map[string]any)
	require.True(t, ok, "execute_command result must decode to a JSON object")
	assert.Equal(t, "host", executeMap["environment"])
	assert.Equal(t, "completed", executeMap["status"])
	assert.Equal(t, json.Number("0"), executeMap["exit_code"])
	assert.Equal(t, "shell-ok", executeMap["stdout"])
	assert.Equal(t, "", executeMap["stderr"])
	assert.EqualValues(t, false, executeMap["truncated"])
	_, hasDuration := executeMap["duration_ms"]
	assert.True(t, hasDuration)
	_, hasMessage := executeMap["message"]
	assert.False(t, hasMessage)

	_, err = executor.ProcessToolCall(t.Context(), llms.ToolCall{
		ID:   "execute_command_invalid",
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      "execute_command",
			Arguments: `{"command":""}`,
		},
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "tool execution failed:")
	assert.Contains(t, err.Error(), "command")

	_, err = executor.ProcessToolCall(t.Context(), llms.ToolCall{
		ID:   "shell_info_invalid",
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      "shell_info",
			Arguments: `{"extra":1}`,
		},
	})
	require.Error(t, err)
	assert.Contains(t, err.Error(), "tool execution failed:")
	assert.Contains(t, err.Error(), "shell_info")

	for _, entry := range logs.All() {
		assert.NotContains(t, entry.Message, "retire the external MCP shell server")
	}

	require.NoError(t, executor.Close())
}

func TestShellRegistrationShellInfoReportsExactMaxOutputBytes(t *testing.T) {
	clearShellRegistrations(t)
	isolateBotIDProvider(t)

	const maxOutputBytes = 9007199254740993
	raw := config.DefaultShellConfig()
	raw.Enabled = true
	raw.Shell = "sh"
	raw.Timeout = "10s"
	raw.MaxOutputBytes = maxOutputBytes
	raw.Environments = map[string]config.ShellEnvironmentConfig{
		"host": {
			Runtime: "host",
			Host:    config.ShellHostConfig{WorkingDir: t.TempDir()},
		},
	}
	setShellRegistrationConfig(t, &config.Config{Shell: raw})

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	infoResult, err := executor.ProcessToolCall(t.Context(), llms.ToolCall{
		ID:   "shell_info_large_max_output_bytes",
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      "shell_info",
			Arguments: `{"environment":"default"}`,
		},
	})
	require.NoError(t, err)
	infoMap, ok := infoResult.(map[string]any)
	require.True(t, ok, "shell_info result must decode to a JSON object")
	assert.Equal(t, json.Number("9007199254740993"), infoMap["max_output_bytes"])
}

func countShellRegistrationName(names []string, want string) int {
	count := 0
	for _, name := range names {
		if name == want {
			count++
		}
	}
	return count
}

func TestShellRegistrationHostWithUnusedCRIEnvironmentFromLoadedConfig(t *testing.T) {
	clearShellRegistrations(t)
	isolateBotIDProvider(t)

	workingDir := t.TempDir()
	cfg := loadShellRegistrationConfig(t, fmt.Sprintf(`tg_token: token
shell:
  enabled: true
  default_environment: host
  shell: sh
  timeout: "10s"
  max_output_bytes: 4096
  cri:
    runtimeEndpoint: "unix:///run/cri-dockerd.sock"
  environments:
    host:
      runtime: host
      host:
        workingDir: %q
    lazy:
      runtime: cri
      cri:
        image: example/shell:test
aletheia:
  enabled: false
`, workingDir))
	require.True(t, cfg.Shell.Enabled)
	require.Equal(t, "host", cfg.Shell.DefaultEnvironment)
	require.Equal(t, "host", cfg.Shell.Environments["host"].Runtime)

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err, "a valid unused CRI environment must not fail host registration")
	t.Cleanup(func() { _ = executor.Close() })

	require.NotNil(t, executor.shellCloser)
	for _, name := range shellRegistrationToolNames {
		assert.Contains(t, executor.ListTools(), name)
	}

	infoTool, err := executor.GetTool("shell_info")
	require.NoError(t, err)
	infoOutput, err := infoTool.Call(t.Context(), `{"environment":"default"}`)
	require.NoError(t, err)
	var infoDocument struct {
		Environment    string `json:"environment"`
		Runtime        string `json:"runtime"`
		Shell          string `json:"shell"`
		Timeout        string `json:"timeout"`
		MaxOutputBytes int    `json:"max_output_bytes"`
		WorkingDir     string `json:"working_dir"`
	}
	require.NoError(t, json.Unmarshal([]byte(infoOutput), &infoDocument))
	assert.Equal(t, "host", infoDocument.Environment)
	assert.Equal(t, "host", infoDocument.Runtime)
	assert.Equal(t, "sh", infoDocument.Shell)
	assert.Equal(t, "10s", infoDocument.Timeout)
	assert.Equal(t, 4096, infoDocument.MaxOutputBytes)
	assert.Equal(t, workingDir, infoDocument.WorkingDir)
}

func TestShellRegistrationDisabledMalformedTypesFromLoadedConfig(t *testing.T) {
	clearShellRegistrations(t)
	isolateBotIDProvider(t)

	cfg := loadShellRegistrationConfig(t, `tg_token: token
shell:
  enabled: false
  max_output_bytes: notanint
  cri:
    runtimeEndpoint: [bad]
  environments:
    bad: [bad]
aletheia:
  enabled: false
`)
	require.False(t, cfg.Shell.Enabled)

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err, "malformed disabled shell fields must not fail registration")
	t.Cleanup(func() { _ = executor.Close() })

	assert.Nil(t, executor.shellCloser)
	for _, name := range shellRegistrationToolNames {
		assert.NotContains(t, executor.ListTools(), name)
	}
}

func TestShellRegistrationMissingIdentityDegrades(t *testing.T) {
	clearShellRegistrations(t)
	isolateBotIDProvider(t)

	base := t.TempDir()
	allowedRoot := filepath.Join(base, "allowed")
	workspace := filepath.Join(allowedRoot, "workspace")
	require.NoError(t, os.MkdirAll(workspace, 0o755))

	raw := config.DefaultShellConfig()
	raw.Enabled = true
	raw.CRI = &config.ShellGlobalCRIConfig{
		InstanceName: "",
		RuntimeEndpoint: fmt.Sprintf(
			"unix://%s",
			filepath.Join(t.TempDir(), "missing.sock"),
		),
	}
	raw.Environments = map[string]config.ShellEnvironmentConfig{
		"cri": {
			Runtime: "cri",
			CRI: config.ShellCRIConfig{
				Image:      "example/shell:test",
				Lifetime:   "1h",
				WorkingDir: "/workspace",
				Volumes: []config.ShellVolume{
					{
						Name:     "workspace",
						HostPath: config.ShellHostPath{Path: workspace, Type: "Directory"},
					},
				},
				VolumeMounts: []config.ShellVolumeMount{
					{Name: "workspace", MountPath: "/workspace"},
				},
			},
		},
	}
	setShellRegistrationConfig(t, &config.Config{
		Shell: raw,
		Filesystem: config.FilesystemConfig{
			Enabled:            true,
			AllowedDirectories: []string{allowedRoot},
		},
	})
	logs := shellRegistrationCaptureLogs(t)

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err, "missing identity must not fail executor construction")
	t.Cleanup(func() { _ = executor.Close() })

	require.NotNil(t, executor.shellCloser)
	for _, name := range shellRegistrationToolNames {
		assert.Contains(t, executor.ListTools(), name)
		assert.Contains(t, schemaNames(executor.GetToolSchemas()), name)
	}

	failures := shellRegistrationStartupFailureEntries(logs)
	require.NotEmpty(t, failures, "startup failure must be logged with component/stage/outcome")
	foundIdentityError := false
	for _, entry := range failures {
		fields := entry.ContextMap()
		errorText := fmt.Sprint(fields["error"])
		if strings.Contains(errorText, "instance identity is unavailable") {
			foundIdentityError = true
		}
	}
	assert.True(t, foundIdentityError, "startup failure log must carry the actionable identity error")
	for _, entry := range logs.All() {
		text := fmt.Sprintf("%s %v", entry.Message, entry.ContextMap())
		assert.NotContains(t, text, "bot-0")
	}

	infoTool, err := executor.GetTool("shell_info")
	require.NoError(t, err)
	infoOutput, err := infoTool.Call(t.Context(), `{"environment":"default"}`)
	require.NoError(t, err)
	assert.NotContains(t, infoOutput, "bot-0")

	var infoDocument struct {
		Environment       string `json:"environment"`
		Runtime           string `json:"runtime"`
		Shell             string `json:"shell"`
		Timeout           string `json:"timeout"`
		MaxOutputBytes    int    `json:"max_output_bytes"`
		Image             string `json:"image"`
		WorkingDir        string `json:"working_dir"`
		Lifetime          string `json:"lifetime"`
		ContainerStatus   string `json:"container_status"`
		RecreationPending bool   `json:"recreation_pending"`
		Mounts            []struct {
			Name                 string `json:"name"`
			HostPath             string `json:"host_path"`
			MountPath            string `json:"mount_path"`
			ReadOnly             bool   `json:"read_only"`
			FilesystemAccessible bool   `json:"filesystem_accessible"`
		} `json:"mounts"`
	}
	require.NoError(t, json.Unmarshal([]byte(infoOutput), &infoDocument))
	assert.Equal(t, "cri", infoDocument.Environment)
	assert.Equal(t, "cri", infoDocument.Runtime)
	assert.Equal(t, "bash", infoDocument.Shell)
	assert.Equal(t, "60s", infoDocument.Timeout)
	assert.Equal(t, 32768, infoDocument.MaxOutputBytes)
	assert.Equal(t, "example/shell:test", infoDocument.Image)
	assert.Equal(t, "/workspace", infoDocument.WorkingDir)
	assert.Equal(t, "1h", infoDocument.Lifetime)
	assert.Equal(t, "unavailable", infoDocument.ContainerStatus)
	assert.False(t, infoDocument.RecreationPending)
	require.Len(t, infoDocument.Mounts, 1)
	assert.Equal(t, "workspace", infoDocument.Mounts[0].Name)
	assert.Equal(t, workspace, infoDocument.Mounts[0].HostPath)
	assert.Equal(t, "/workspace", infoDocument.Mounts[0].MountPath)
	assert.False(t, infoDocument.Mounts[0].ReadOnly)
	assert.True(t, infoDocument.Mounts[0].FilesystemAccessible)

	executeTool, err := executor.GetTool("execute_command")
	require.NoError(t, err)
	_, err = executeTool.Call(t.Context(), `{"command":"true"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "instance identity is unavailable")
	assert.Contains(t, err.Error(), "shell.cri.instanceName")
	assert.NotContains(t, err.Error(), "bot-0")

	require.NoError(t, executor.Close())
}

type shellRegistrationCloser struct {
	calls int
	err   error
}

func (c *shellRegistrationCloser) Close() error {
	c.calls++
	return c.err
}

func stubShellRegistrationMCPClose(t *testing.T, fn func() error) {
	t.Helper()
	previous := mcpCloseClients
	mcpCloseClients = fn
	t.Cleanup(func() { mcpCloseClients = previous })
}

func TestShellRegistrationCloseJoining(t *testing.T) {
	t.Run("shell closer error propagates and mcp is still called", func(t *testing.T) {
		shellErr := errors.New("shell closer sentinel")
		shellCloser := &shellRegistrationCloser{err: shellErr}
		mcpCalls := 0
		stubShellRegistrationMCPClose(t, func() error {
			mcpCalls++
			return nil
		})
		executor := &ToolExecutor{shellCloser: shellCloser}

		err := executor.Close()
		require.ErrorIs(t, err, shellErr)
		assert.Equal(t, 1, shellCloser.calls)
		assert.Equal(t, 1, mcpCalls)
	})

	t.Run("both closer errors are joined and both closers run once", func(t *testing.T) {
		shellErr := errors.New("shell closer sentinel")
		mcpErr := errors.New("mcp closer sentinel")
		shellCloser := &shellRegistrationCloser{err: shellErr}
		mcpCalls := 0
		stubShellRegistrationMCPClose(t, func() error {
			mcpCalls++
			return mcpErr
		})
		executor := &ToolExecutor{shellCloser: shellCloser}

		err := executor.Close()
		require.ErrorIs(t, err, shellErr)
		require.ErrorIs(t, err, mcpErr)
		assert.Equal(t, 1, shellCloser.calls)
		assert.Equal(t, 1, mcpCalls)
		assert.Contains(t, err.Error(), shellErr.Error())
		assert.Contains(t, err.Error(), mcpErr.Error())
	})

	t.Run("mcp error only is returned", func(t *testing.T) {
		mcpErr := errors.New("mcp closer sentinel")
		mcpCalls := 0
		stubShellRegistrationMCPClose(t, func() error {
			mcpCalls++
			return mcpErr
		})
		executor := &ToolExecutor{}

		err := executor.Close()
		require.ErrorIs(t, err, mcpErr)
		assert.Equal(t, 1, mcpCalls)
	})

	t.Run("both succeed returns nil and runs both once", func(t *testing.T) {
		shellCloser := &shellRegistrationCloser{}
		mcpCalls := 0
		stubShellRegistrationMCPClose(t, func() error {
			mcpCalls++
			return nil
		})
		executor := &ToolExecutor{shellCloser: shellCloser}

		require.NoError(t, executor.Close())
		assert.Equal(t, 1, shellCloser.calls)
		assert.Equal(t, 1, mcpCalls)
	})

	t.Run("disabled shell preserves existing mcp close behavior", func(t *testing.T) {
		executor := &ToolExecutor{}
		require.NoError(t, executor.Close())
	})
}
