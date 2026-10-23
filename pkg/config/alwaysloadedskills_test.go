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
	cfg, err := loadWorkerYAMLErr(t, "tgToken: token\n")
	require.NoError(t, err)
	assert.Empty(t, cfg.AlwaysLoadedSkills)
}

// TestAlwaysLoadedSkills_FromYAML verifies that the file key populates the
// list with all entries in order.
func TestAlwaysLoadedSkills_FromYAML(t *testing.T) {
	cfg, err := loadWorkerYAMLErr(t, "tgToken: token\nalwaysLoadedSkills:\n  - \"alpha\"\n  - \"beta\"\n")
	require.NoError(t, err)
	require.Len(t, cfg.AlwaysLoadedSkills, 2)
	assert.Equal(t, "alpha", cfg.AlwaysLoadedSkills[0])
	assert.Equal(t, "beta", cfg.AlwaysLoadedSkills[1])
}

// TestAlwaysLoadedSkills_EnvAliasResolution empirically pins what the
// implicit TG_BOT_ALWAYSLOADEDSKILLS alias does. The key gets no explicit
// BindEnv; the alias arises from AutomaticEnv uppercasing the registered
// key. The assertions pin exactly what was observed, in the
// "pin the actual behavior" style: a comma-separated env string decodes
// into the list, and the env value overrides the file value.
func TestAlwaysLoadedSkills_EnvAliasResolution(t *testing.T) {
	t.Run("env only", func(t *testing.T) {
		t.Setenv("TG_BOT_ALWAYSLOADEDSKILLS", "alpha,beta")
		cfg, err := loadWorkerYAMLErr(t, "tgToken: token\n")
		require.NoError(t, err)
		assert.Equal(t, []string{"alpha", "beta"}, cfg.AlwaysLoadedSkills,
			"pin the actual behavior: the automatic alias resolves and the comma-separated string decodes into the list")
	})

	t.Run("env vs file", func(t *testing.T) {
		t.Setenv("TG_BOT_ALWAYSLOADEDSKILLS", "alpha,beta")
		cfg, err := loadWorkerYAMLErr(t, "tgToken: token\nalwaysLoadedSkills: [from-file]\n")
		require.NoError(t, err)
		assert.Equal(t, []string{"alpha", "beta"}, cfg.AlwaysLoadedSkills,
			"pin the actual behavior: the env alias wins over the file value (env > file precedence)")
	})
}
