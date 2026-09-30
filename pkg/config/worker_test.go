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
			require.Error(t, err, "idleRetireTimeout %q", tt.value)
			assert.Contains(t, err.Error(), tt.contains)
		} else {
			require.NoError(t, err)
			assert.Equal(t, tt.want, got)
		}
		got, err = w.GetSuspendCooldown()
		if tt.wantErr {
			require.Error(t, err, "suspendCooldown %q", tt.value)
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
			yaml:     "tgToken: token\nworker:\n  poolMaxWorkers: 0\n",
			contains: "worker.poolMaxWorkers must be at least 1, got: 0",
		},
		{
			name:     "negative pool workers",
			yaml:     "tgToken: token\nworker:\n  poolMaxWorkers: -3\n",
			contains: "worker.poolMaxWorkers must be at least 1, got: -3",
		},
		{
			name:     "zero queue size means unbounded admission",
			yaml:     "tgToken: token\nworker:\n  poolQueueSize: 0\n",
			contains: "worker.poolQueueSize must be at least 1",
		},
		{
			name:     "explicit empty duration",
			yaml:     "tgToken: token\nworker:\n  idleRetireTimeout: \"\"\n",
			contains: "worker.idleRetireTimeout must not be empty",
		},
		{
			name:     "zero duration",
			yaml:     "tgToken: token\nworker:\n  suspendCooldown: \"0s\"\n",
			contains: "worker.suspendCooldown must be strictly positive",
		},
		{
			name:     "negative duration",
			yaml:     "tgToken: token\nworker:\n  idleRetireTimeout: \"-5m\"\n",
			contains: "worker.idleRetireTimeout must be strictly positive",
		},
		{
			name:     "garbage duration",
			yaml:     "tgToken: token\nworker:\n  suspendCooldown: \"abc\"\n",
			contains: "invalid worker.suspendCooldown",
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
			yaml:     "worker:\n  poolMaxWorkers: \"4\"\n",
			contains: "worker key \"poolmaxworkers\" must be a whole number",
		},
		{
			name:     "fractional pool value",
			yaml:     "worker:\n  poolMaxWorkers: 2.5\n",
			contains: "must be a whole number, got 2.5",
		},
		{
			name:     "boolean pool value",
			yaml:     "worker:\n  poolQueueSize: true\n",
			contains: "must be a whole number, got bool",
		},
		{
			name:     "list duration",
			yaml:     "worker:\n  idleRetireTimeout:\n    - \"10m\"\n",
			contains: "must be a duration string",
		},
		{
			name:     "object duration",
			yaml:     "worker:\n  suspendCooldown:\n    minutes: 1\n",
			contains: "must be a duration string",
		},
		{
			name:     "numeric duration",
			yaml:     "worker:\n  idleRetireTimeout: 10\n",
			contains: "duration string like \"10m\", got int",
		},
		{
			name:     "scalar worker section",
			yaml:     "worker: 5\n",
			contains: "worker section must be a mapping",
		},
		{
			name:     "null key value",
			yaml:     "worker:\n  poolMaxWorkers: null\n",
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
		cfg, err := loadWorkerYAMLErr(t, `tgToken: token
worker:
  poolMaxWorkers: 4
  poolQueueSize: 7
  idleRetireTimeout: "45m"
  suspendCooldown: "2m"
`)
		require.NoError(t, err)
		assert.Equal(t, 4, cfg.Worker.PoolMaxWorkers)
		assert.Equal(t, 7, cfg.Worker.PoolQueueSize)
		assert.Equal(t, "45m", cfg.Worker.IdleRetireTimeout)
		assert.Equal(t, "2m", cfg.Worker.SuspendCooldown)
		assert.NoError(t, cfg.validate())
	})

	t.Run("partial override keeps other defaults", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, "tgToken: token\nworker:\n  poolMaxWorkers: 3\n")
		require.NoError(t, err)
		assert.Equal(t, 3, cfg.Worker.PoolMaxWorkers)
		assert.Equal(t, 100, cfg.Worker.PoolQueueSize)
		assert.Equal(t, "10m", cfg.Worker.IdleRetireTimeout)
		assert.Equal(t, "1m", cfg.Worker.SuspendCooldown)
	})

	t.Run("omitted section defaults entirely", func(t *testing.T) {
		cfg, err := loadWorkerYAMLErr(t, "tgToken: token\ndbPath: /tmp/x\n")
		require.NoError(t, err)
		assert.Equal(t, DefaultWorkerConfig(), cfg.Worker)
	})
}

// Actual env behavior through the full production decode sequence: nested
// worker leaves have no binding, but the whole-struct decode resolves every
// leaf through AutomaticEnv, whose nested spelling joins the key path with
// dots. The dotted spelling overrides the file value; the snake-case
// spelling the explicit flat bindings use never resolves for a nested key.
// If the whole-struct decode is ever dropped from the production load, the
// dotted subtest fails and this test, the struct comment on WorkerConfig,
// and the documented behavior must be updated together.
func TestWorkerSection_EnvOverrideBehavior(t *testing.T) {
	t.Run("dotted AutomaticEnv spelling overrides the file value", func(t *testing.T) {
		t.Setenv("TG_BOT_WORKER.POOLMAXWORKERS", "5")
		cfg, err := loadWorkerYAMLErr(t, "tgToken: token\nworker:\n  poolMaxWorkers: 3\n")
		require.NoError(t, err)
		assert.Equal(t, 5, cfg.Worker.PoolMaxWorkers,
			"pin the actual behavior: the dotted spelling wins through the whole-struct decode")
	})

	t.Run("snake-case spelling does not override", func(t *testing.T) {
		t.Setenv("TG_BOT_WORKER_POOLMAXWORKERS", "5")
		cfg, err := loadWorkerYAMLErr(t, "tgToken: token\nworker:\n  poolMaxWorkers: 3\n")
		require.NoError(t, err)
		assert.Equal(t, 3, cfg.Worker.PoolMaxWorkers,
			"the snake-case spelling never resolves for a nested key, binding or not")
	})
}
