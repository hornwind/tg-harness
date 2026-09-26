package config

import (
	"testing"
	"time"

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

	acc := defaultConfig.GetDelegateTaskConfig()
	assert.Equal(t, defaultConfig.DelegateTask, *acc)
	assert.Equal(t, "70m", acc.Timeout)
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
