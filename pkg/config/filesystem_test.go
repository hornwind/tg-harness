package config

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// All tests here decode through loadWorkerYAMLErr (defined in worker_test.go):
// it runs the production sequence - defaults, env machinery, file read,
// loadFromViper, and the whole-struct v.Unmarshal - on a fresh viper instance.

func TestFilesystemConfig_Defaults(t *testing.T) {
	cfg, err := loadWorkerYAMLErr(t, "tg_token: token\n")
	require.NoError(t, err)
	assert.False(t, cfg.Filesystem.Enabled)
	assert.Empty(t, cfg.Filesystem.AllowedDirectories)
	assert.Equal(t, DefaultFilesystemConfig(), cfg.Filesystem)
}

func TestFilesystemConfig_GetterReflectsRootField(t *testing.T) {
	cfg := &Config{Filesystem: DefaultFilesystemConfig()}
	getter := cfg.GetFilesystemConfig()
	assert.Same(t, &cfg.Filesystem, getter)

	cfg.Filesystem = FilesystemConfig{
		Enabled:            true,
		AllowedDirectories: []string{"/tmp/a"},
	}
	assert.True(t, getter.Enabled)
	assert.Equal(t, []string{"/tmp/a"}, getter.AllowedDirectories)
}

func TestFilesystemConfig_FromYAML(t *testing.T) {
	cfg, err := loadWorkerYAMLErr(t, "tg_token: token\nfilesystem: { enabled: true, allowed_directories: [dirA, dirB] }\n")
	require.NoError(t, err)
	assert.True(t, cfg.Filesystem.Enabled)
	assert.Equal(t, []string{"dirA", "dirB"}, cfg.Filesystem.AllowedDirectories)
}

func TestFilesystemConfig_EnvEnabled(t *testing.T) {
	t.Setenv("TG_BOT_FILESYSTEM_ENABLED", "true")
	cfg, err := loadWorkerYAMLErr(t, "tg_token: token\n")
	require.NoError(t, err)
	assert.True(t, cfg.Filesystem.Enabled)
	assert.Empty(t, cfg.Filesystem.AllowedDirectories)
}

func TestFilesystemConfig_EnvAllowedDirectories(t *testing.T) {
	t.Setenv("TG_BOT_FILESYSTEM_ALLOWED_DIRECTORIES", "/tmp/a,/tmp/b")
	cfg, err := loadWorkerYAMLErr(t, "tg_token: token\n")
	require.NoError(t, err)
	assert.False(t, cfg.Filesystem.Enabled)
	assert.Equal(t, []string{"/tmp/a", "/tmp/b"}, cfg.Filesystem.AllowedDirectories)
}

func TestFilesystemConfig_EnvOverridesYAML(t *testing.T) {
	const yamlStr = `tg_token: token
filesystem:
  enabled: false
  allowed_directories:
    - /tmp/fileA
    - /tmp/fileB
`

	t.Run("env true and env list win over yaml", func(t *testing.T) {
		t.Setenv("TG_BOT_FILESYSTEM_ENABLED", "true")
		t.Setenv("TG_BOT_FILESYSTEM_ALLOWED_DIRECTORIES", "/tmp/envA,/tmp/envB")
		cfg, err := loadWorkerYAMLErr(t, yamlStr)
		require.NoError(t, err)
		assert.True(t, cfg.Filesystem.Enabled)
		assert.Equal(t, []string{"/tmp/envA", "/tmp/envB"}, cfg.Filesystem.AllowedDirectories)
	})

	t.Run("env false wins over yaml true", func(t *testing.T) {
		t.Setenv("TG_BOT_FILESYSTEM_ENABLED", "false")
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
filesystem:
  enabled: true
  allowed_directories:
    - /tmp/fileA
`)
		require.NoError(t, err)
		assert.False(t, cfg.Filesystem.Enabled)
		assert.Equal(t, []string{"/tmp/fileA"}, cfg.Filesystem.AllowedDirectories)
	})
}

func TestFilesystemConfig_EmptyEnvFallsBackToYAML(t *testing.T) {
	const yamlStr = `tg_token: token
filesystem:
  enabled: true
  allowed_directories:
    - /tmp/yamlA
    - /tmp/yamlB
`
	want := FilesystemConfig{
		Enabled:            true,
		AllowedDirectories: []string{"/tmp/yamlA", "/tmp/yamlB"},
	}

	t.Run("absent env keeps yaml", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, yamlStr)
		require.NoError(t, err)
		assert.Equal(t, want, cfg.Filesystem)
	})

	t.Run("empty enabled env falls back to yaml", func(t *testing.T) {
		t.Setenv("TG_BOT_FILESYSTEM_ENABLED", "")
		cfg, err := loadWorkerYAMLErr(t, yamlStr)
		require.NoError(t, err)
		assert.Equal(t, want, cfg.Filesystem)
	})

	t.Run("empty allowed directories env falls back to yaml", func(t *testing.T) {
		t.Setenv("TG_BOT_FILESYSTEM_ALLOWED_DIRECTORIES", "")
		cfg, err := loadWorkerYAMLErr(t, yamlStr)
		require.NoError(t, err)
		assert.Equal(t, want, cfg.Filesystem)
	})
}

func TestFilesystemConfig_CommaEdgePreservesEmptyElements(t *testing.T) {
	t.Setenv("TG_BOT_FILESYSTEM_ALLOWED_DIRECTORIES", "/tmp/a,,/tmp/b,")
	cfg, err := loadWorkerYAMLErr(t, "tg_token: token\n")
	require.NoError(t, err)
	assert.Equal(t, []string{"/tmp/a", "", "/tmp/b", ""}, cfg.Filesystem.AllowedDirectories)
}

func TestFilesystemConfig_DisabledValidation(t *testing.T) {
	defaultCfg := DefaultFilesystemConfig()
	assert.NoError(t, defaultCfg.validate())

	disabled := minimalValidConfig()
	disabled.Filesystem = DefaultFilesystemConfig()
	assert.NoError(t, disabled.validate())

	enabled := minimalValidConfig()
	enabled.Filesystem = FilesystemConfig{
		Enabled:            true,
		AllowedDirectories: []string{"", "/does-not-exist"},
	}
	assert.NoError(t, enabled.validate(), "directory validity is checked at tool construction, not config load")
}
