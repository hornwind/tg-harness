package config

import (
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/spf13/cobra"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/pkg/logging"
)

// captureConfigLogs swaps the global logging singleton's underlying zap
// logger for an observer-backed one and returns the observer; the original
// is restored on cleanup.
func captureConfigLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, obs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return obs
}

// TestDefaultDelegateTaskConfig pins the delegate_task defaults.
func TestDefaultDelegateTaskConfig(t *testing.T) {
	cfg := DefaultDelegateTaskConfig()
	assert.Equal(t, "70m", cfg.Timeout)
	assert.Equal(t, 1, cfg.MaxDepth)

	acc := defaultConfig.GetDelegateTaskConfig()
	assert.Equal(t, defaultConfig.DelegateTask, *acc)
	assert.Equal(t, "70m", acc.Timeout)
}

func TestDelegateTaskMaxDepthConfigLoad(t *testing.T) {
	previousConfig := GetConfig()
	t.Cleanup(func() { SetConfig(previousConfig) })
	tests := []struct {
		name string
		yaml string
		want int
	}{
		{name: "missing", yaml: "timeout: 70m", want: 1},
		{name: "disabled", yaml: "max_depth: 0"},
		{name: "default explicit", yaml: "max_depth: 1", want: 1},
		{name: "nested", yaml: "max_depth: 2", want: 2},
		{name: "larger", yaml: "max_depth: 20", want: 20},
		{name: "negative", yaml: "max_depth: -1", want: -1},
		{name: "malformed", yaml: "max_depth: two", want: -1},
		{name: "fractional", yaml: "max_depth: 1.5", want: -1},
		{name: "boolean", yaml: "max_depth: true", want: -1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			file := filepath.Join(t.TempDir(), "config.yaml")
			yaml := fmt.Sprintf("tg_token: test-token\ndelegate_task:\n  %s\n", tt.yaml)
			require.NoError(t, os.WriteFile(file, []byte(yaml), 0o600))
			cmd := &cobra.Command{}
			SetFlags(cmd)
			require.NoError(t, cmd.PersistentFlags().Set("config", file))
			cfg, err := InitConfig(cmd)
			if tt.want < 0 {
				require.ErrorContains(t, err, "max_depth")
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tt.want, cfg.GetDelegateTaskConfig().MaxDepth)
		})
	}
}

func TestDelegateTaskConfig_GetTimeout(t *testing.T) {
	tests := []struct {
		name       string
		configured string
		want       time.Duration
		wantErr    bool
		wantWarn   bool
	}{
		{name: "empty selects default", configured: "", want: 70 * time.Minute},
		{name: "valid above floor", configured: "90m", want: 90 * time.Minute},
		{name: "exactly at floor is accepted", configured: "60m", want: 60 * time.Minute},
		{name: "below floor falls back to default", configured: "20m", want: 70 * time.Minute, wantWarn: true},
		{name: "garbage returns error", configured: "not-a-duration", wantErr: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			obs := captureConfigLogs(t)
			cfg := &DelegateTaskConfig{Timeout: tc.configured}

			got, err := cfg.GetTimeout()

			if tc.wantErr {
				require.Error(t, err)
				return
			}
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)

			warned := false
			for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
				if e.Message == "delegate_task timeout is below the 60m floor; falling back to the default" {
					warned = true
				}
			}
			assert.Equal(t, tc.wantWarn, warned,
				"floor fallback warn expected=%v", tc.wantWarn)
		})
	}
}
