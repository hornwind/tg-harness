package config

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// All tests here decode through loadWorkerYAMLErr (defined in
// worker_test.go): it is the shared harness that runs the exact production
// decode sequence - defaults, env machinery, file read, loadFromViper, and
// the whole-struct v.Unmarshal - on a fresh viper instance, so what these
// tests observe is what the production load path produces.

// TestAlwaysLoadedSkills_DefaultEmpty verifies that omitting the key leaves
// the list empty: no always-loaded skills unless configured.
func TestAlwaysLoadedSkills_DefaultEmpty(t *testing.T) {
	cfg, err := loadWorkerYAMLErr(t, "tg_token: token\n")
	require.NoError(t, err)
	assert.Empty(t, cfg.AlwaysLoadedSkills)
}

// TestAlwaysLoadedSkills_FromYAML verifies that the file key populates the
// list with all entries in order.
func TestAlwaysLoadedSkills_FromYAML(t *testing.T) {
	cfg, err := loadWorkerYAMLErr(t, "tg_token: token\nalways_loaded_skills:\n  - \"alpha\"\n  - \"beta\"\n")
	require.NoError(t, err)
	require.Len(t, cfg.AlwaysLoadedSkills, 2)
	assert.Equal(t, "alpha", cfg.AlwaysLoadedSkills[0])
	assert.Equal(t, "beta", cfg.AlwaysLoadedSkills[1])
}

// TestAlwaysLoadedSkills_EnvResolution verifies the canonical snake_case
// environment key, which AutomaticEnv resolves without an explicit binding.
func TestAlwaysLoadedSkills_EnvResolution(t *testing.T) {
	t.Run("env only", func(t *testing.T) {
		t.Setenv("TG_BOT_ALWAYS_LOADED_SKILLS", "alpha,beta")
		cfg, err := loadWorkerYAMLErr(t, "tg_token: token\n")
		require.NoError(t, err)
		assert.Equal(t, []string{"alpha", "beta"}, cfg.AlwaysLoadedSkills,
			"the canonical environment key resolves and the comma-separated string decodes into the list")
	})

	t.Run("env vs file", func(t *testing.T) {
		t.Setenv("TG_BOT_ALWAYS_LOADED_SKILLS", "alpha,beta")
		cfg, err := loadWorkerYAMLErr(t, "tg_token: token\nalways_loaded_skills: [from-file]\n")
		require.NoError(t, err)
		assert.Equal(t, []string{"alpha", "beta"}, cfg.AlwaysLoadedSkills,
			"the environment value wins over the file value")
	})
}
