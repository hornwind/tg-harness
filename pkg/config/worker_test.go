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

// P1: the defaults preserve the previous numeric budget exactly.
func TestDefaultWorkerConfig_ExactValues(t *testing.T) {
	d := DefaultWorkerConfig()
	assert.Equal(t, 10, d.PoolMaxWorkers)
	assert.Equal(t, 100, d.PoolQueueSize)
	assert.Equal(t, "10m", d.IdleRetireTimeout)
	assert.Equal(t, "1m", d.SuspendCooldown)
}

// P2: duration getters parse positive values and reject empty, zero,
// negative, and unparseable ones.
func TestWorkerDurationGetters(t *testing.T) {
	cases := []struct {
		value    string
		want     time.Duration
		wantErr  bool
		contains string
	}{
		{value: "10m", want: 10 * time.Minute},
		{value: "90s", want: 90 * time.Second},
		{value: "1h30m", want: 90 * time.Minute},
		{value: "", wantErr: true, contains: "must not be empty"},
		{value: "0s", wantErr: true, contains: "strictly positive"},
		{value: "-5m", wantErr: true, contains: "strictly positive"},
		{value: "abc", wantErr: true, contains: "invalid"},
	}
	for _, tt := range cases {
		w := &WorkerConfig{IdleRetireTimeout: tt.value, SuspendCooldown: tt.value}
		got, err := w.GetIdleRetireTimeout()
		if tt.wantErr {
			require.Error(t, err, "idle_retire_timeout %q", tt.value)
			assert.Contains(t, err.Error(), tt.contains)
		} else {
			require.NoError(t, err)
			assert.Equal(t, tt.want, got)
		}
		got, err = w.GetSuspendCooldown()
		if tt.wantErr {
			require.Error(t, err, "suspend_cooldown %q", tt.value)
			assert.Contains(t, err.Error(), tt.contains)
		} else {
			require.NoError(t, err)
			assert.Equal(t, tt.want, got)
		}
	}
}

// loadWorkerYAMLErr drives the full production decode sequence and returns
// the load error, so strict-subtree rejections surface instead of aborting.
// The production env machinery is active on this viper instance, and the
// whole-struct Unmarshal that production runs after the section loads is
// included: that decode resolves every leaf through env lookup, which is
// the only place a TG_BOT spelling can override a nested worker value.
func loadWorkerYAMLErr(t *testing.T, yamlStr string) (*Config, error) {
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
	if err := v.Unmarshal(cfg); err != nil {
		return cfg, fmt.Errorf("unable to decode into struct: %w", err)
	}
	return cfg, nil
}

// P3: the real load + validate reject nonpositive pool numbers and invalid
// durations, each with the exact message pattern.
func TestWorkerValidation_RealLoad(t *testing.T) {
	cases := []struct {
		name     string
		yaml     string
		loadErr  bool
		contains string
	}{
		{
			name:     "zero pool workers",
			yaml:     "tg_token: token\nworker:\n  pool_max_workers: 0\n",
			contains: "worker.pool_max_workers must be at least 1, got: 0",
		},
		{
			name:     "negative pool workers",
			yaml:     "tg_token: token\nworker:\n  pool_max_workers: -3\n",
			contains: "worker.pool_max_workers must be at least 1, got: -3",
		},
		{
			name:     "zero queue size means unbounded admission",
			yaml:     "tg_token: token\nworker:\n  pool_queue_size: 0\n",
			contains: "worker.pool_queue_size must be at least 1",
		},
		{
			name:     "explicit empty duration",
			yaml:     "tg_token: token\nworker:\n  idle_retire_timeout: \"\"\n",
			contains: "worker.idle_retire_timeout must not be empty",
		},
		{
			name:     "zero duration",
			yaml:     "tg_token: token\nworker:\n  suspend_cooldown: \"0s\"\n",
			contains: "worker.suspend_cooldown must be strictly positive",
		},
		{
			name:     "negative duration",
			yaml:     "tg_token: token\nworker:\n  idle_retire_timeout: \"-5m\"\n",
			contains: "worker.idle_retire_timeout must be strictly positive",
		},
		{
			name:     "garbage duration",
			yaml:     "tg_token: token\nworker:\n  suspend_cooldown: \"abc\"\n",
			contains: "invalid worker.suspend_cooldown",
		},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			cfg, err := loadWorkerYAMLErr(t, tt.yaml)
			require.NoError(t, err, "type-valid values load; validation rejects them")
			err = cfg.validate()
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.contains)
		})
	}
}

// The strict subtree rejects unknown keys and wrong types through the real
// loader, naming the offending key.
func TestWorkerStrictSubtree_Rejections(t *testing.T) {
	cases := []struct {
		name     string
		yaml     string
		contains string
	}{
		{
			name:     "unknown nested key",
			yaml:     "worker:\n  retireAfter: \"10m\"\n",
			contains: "unknown key \"retireafter\" in worker section",
		},
		{
			name:     "typo in pool key",
			yaml:     "worker:\n  poolMaxWorker: 4\n",
			contains: "unknown key \"poolmaxworker\"",
		},
		{
			name:     "string pool value",
			yaml:     "worker:\n  pool_max_workers: \"4\"\n",
			contains: "worker key \"pool_max_workers\" must be a whole number",
		},
		{
			name:     "fractional pool value",
			yaml:     "worker:\n  pool_max_workers: 2.5\n",
			contains: "must be a whole number, got 2.5",
		},
		{
			name:     "boolean pool value",
			yaml:     "worker:\n  pool_queue_size: true\n",
			contains: "must be a whole number, got bool",
		},
		{
			name:     "list duration",
			yaml:     "worker:\n  idle_retire_timeout:\n    - \"10m\"\n",
			contains: "must be a duration string",
		},
		{
			name:     "object duration",
			yaml:     "worker:\n  suspend_cooldown:\n    minutes: 1\n",
			contains: "must be a duration string",
		},
		{
			name:     "numeric duration",
			yaml:     "worker:\n  idle_retire_timeout: 10\n",
			contains: "duration string like \"10m\", got int",
		},
		{
			name:     "scalar worker section",
			yaml:     "worker: 5\n",
			contains: "worker section must be a mapping",
		},
		{
			name:     "null key value",
			yaml:     "worker:\n  pool_max_workers: null\n",
			contains: "carries no value",
		},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			_, err := loadWorkerYAMLErr(t, tt.yaml)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.contains)
		})
	}
}

// P4: defaults plus overrides round-trip through setDefaults and the
// production decode path.
func TestWorkerRoundTrip_DefaultsAndOverrides(t *testing.T) {
	t.Run("valid overrides", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, `tg_token: token
worker:
  pool_max_workers: 4
  pool_queue_size: 7
  idle_retire_timeout: "45m"
  suspend_cooldown: "2m"
`)
		require.NoError(t, err)
		assert.Equal(t, 4, cfg.Worker.PoolMaxWorkers)
		assert.Equal(t, 7, cfg.Worker.PoolQueueSize)
		assert.Equal(t, "45m", cfg.Worker.IdleRetireTimeout)
		assert.Equal(t, "2m", cfg.Worker.SuspendCooldown)
		assert.NoError(t, cfg.validate())
	})

	t.Run("partial override keeps other defaults", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, "tg_token: token\nworker:\n  pool_max_workers: 3\n")
		require.NoError(t, err)
		assert.Equal(t, 3, cfg.Worker.PoolMaxWorkers)
		assert.Equal(t, 100, cfg.Worker.PoolQueueSize)
		assert.Equal(t, "10m", cfg.Worker.IdleRetireTimeout)
		assert.Equal(t, "1m", cfg.Worker.SuspendCooldown)
	})

	t.Run("omitted section defaults entirely", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, "tg_token: token\ndb_path: /tmp/x\n")
		require.NoError(t, err)
		assert.Equal(t, DefaultWorkerConfig(), cfg.Worker)
	})
}

// Actual env behavior through the full production decode sequence: nested
// worker leaves have no binding, but the whole-struct decode resolves every
// leaf through AutomaticEnv, whose nested spelling joins the key path with
// dots. The dotted spelling overrides the file value; the flat spelling does
// not resolve for a nested key.
// If the whole-struct decode is ever dropped from the production load, the
// dotted subtest fails and this test, the struct comment on WorkerConfig,
// and the documented behavior must be updated together.
func TestWorkerSection_EnvOverrideBehavior(t *testing.T) {
	t.Run("canonical dotted AutomaticEnv spelling overrides the file value", func(t *testing.T) {
		t.Setenv("TG_BOT_WORKER.POOL_MAX_WORKERS", "5")
		cfg, err := loadWorkerYAMLErr(t, "tg_token: token\nworker:\n  pool_max_workers: 3\n")
		require.NoError(t, err)
		assert.Equal(t, 5, cfg.Worker.PoolMaxWorkers,
			"the canonical dotted spelling wins through the whole-struct decode")
	})

	t.Run("flat spelling does not override", func(t *testing.T) {
		t.Setenv("TG_BOT_WORKER_POOL_MAX_WORKERS", "5")
		cfg, err := loadWorkerYAMLErr(t, "tg_token: token\nworker:\n  pool_max_workers: 3\n")
		require.NoError(t, err)
		assert.Equal(t, 3, cfg.Worker.PoolMaxWorkers,
			"the flat spelling does not resolve for a nested key")
	})
}
