package sessioncompact

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/pkg/logging"
)

func observedLogger() (*logging.Logger, *observer.ObservedLogs) {
	core, logs := observer.New(zapcore.WarnLevel)
	return &logging.Logger{SugaredLogger: zap.New(core).Sugar()}, logs
}

func TestComputeLimits_Table(t *testing.T) {
	cases := []struct {
		name          string
		input         LimitInput
		wantReserve   int
		wantSource    ReserveSource
		wantTarget    int
		wantTrigger   int
		wantInput     int
		wantEffective int
		wantWarning   bool
		wantOriginal  int
		wantCorrected int
	}{
		{
			name: "128K explicit 16K reserve",
			input: LimitInput{
				Backend: "primary", ContextTokens: 131072,
				TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 16384,
			},
			wantReserve: 16384, wantSource: ReserveExplicit,
			wantTarget: 65536, wantTrigger: 98304, wantInput: 114688, wantEffective: 98304,
		},
		{
			name: "128K automatic max tokens hint",
			input: LimitInput{
				Backend: "primary", ContextTokens: 131072,
				TargetRatio: 0.50, TriggerRatio: 0.75, MaxTokensHint: 20000,
			},
			wantReserve: 20000, wantSource: ReserveMaxTokensHint,
			wantTarget: 65536, wantTrigger: 98304, wantInput: 111072, wantEffective: 98304,
		},
		{
			name: "128K automatic trial reserve",
			input: LimitInput{
				Backend: "primary", ContextTokens: 131072,
				TargetRatio: 0.50, TriggerRatio: 0.75,
			},
			wantReserve: 16384, wantSource: ReserveTrial,
			wantTarget: 65536, wantTrigger: 98304, wantInput: 114688, wantEffective: 98304,
		},
		{
			name: "automatic trial ceiling",
			input: LimitInput{
				Backend: "primary", ContextTokens: 1001,
				TargetRatio: 0.50, TriggerRatio: 0.75,
			},
			wantReserve: 126, wantSource: ReserveTrial,
			wantTarget: 500, wantTrigger: 750, wantInput: 875, wantEffective: 750,
		},
		{
			name: "automatic trial capped",
			input: LimitInput{
				Backend: "primary", ContextTokens: 300000,
				TargetRatio: 0.50, TriggerRatio: 0.75,
			},
			wantReserve: 32768, wantSource: ReserveTrial,
			wantTarget: 150000, wantTrigger: 225000, wantInput: 267232, wantEffective: 225000,
		},
		{
			name: "automatic trial cap exact",
			input: LimitInput{
				Backend: "primary", ContextTokens: 262144,
				TargetRatio: 0.50, TriggerRatio: 0.75,
			},
			wantReserve: 32768, wantSource: ReserveTrial,
			wantTarget: 131072, wantTrigger: 196608, wantInput: 229376, wantEffective: 196608,
		},
		{
			name: "automatic trial cap just above",
			input: LimitInput{
				Backend: "primary", ContextTokens: 262145,
				TargetRatio: 0.50, TriggerRatio: 0.75,
			},
			wantReserve: 32768, wantSource: ReserveTrial,
			wantTarget: 131072, wantTrigger: 196608, wantInput: 229377, wantEffective: 196608,
		},
		{
			name: "explicit reserve lowers effective trigger",
			input: LimitInput{
				Backend: "primary", ContextTokens: 131072,
				TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 50000,
			},
			wantReserve: 50000, wantSource: ReserveExplicit,
			wantTarget: 65536, wantTrigger: 98304, wantInput: 81072, wantEffective: 81072,
		},
		{
			name: "automatic hint lowers effective trigger",
			input: LimitInput{
				Backend: "primary", ContextTokens: 131072,
				TargetRatio: 0.50, TriggerRatio: 0.75, MaxTokensHint: 50000,
			},
			wantReserve: 50000, wantSource: ReserveMaxTokensHint,
			wantTarget: 65536, wantTrigger: 98304, wantInput: 81072, wantEffective: 81072,
		},
		{
			name: "automatic hint corrected",
			input: LimitInput{
				Backend: "primary", ContextTokens: 32768,
				TargetRatio: 0.50, TriggerRatio: 0.75, MaxTokensHint: 20480,
			},
			wantReserve: 8192, wantSource: ReserveCorrected,
			wantTarget: 16384, wantTrigger: 24576, wantInput: 24576, wantEffective: 24576,
			wantWarning: true, wantOriginal: 20480, wantCorrected: 8192,
		},
		{
			name: "automatic trial corrected",
			input: LimitInput{
				Backend: "primary", ContextTokens: 10,
				TargetRatio: 0.80, TriggerRatio: 0.90,
			},
			wantReserve: 1, wantSource: ReserveCorrected,
			wantTarget: 8, wantTrigger: 9, wantInput: 9, wantEffective: 9,
			wantWarning: true, wantOriginal: 2, wantCorrected: 1,
		},
		{
			name: "explicit maximum valid reserve",
			input: LimitInput{
				Backend: "primary", ContextTokens: 131072,
				TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 65535,
			},
			wantReserve: 65535, wantSource: ReserveExplicit,
			wantTarget: 65536, wantTrigger: 98304, wantInput: 65537, wantEffective: 65537,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			logger, logs := observedLogger()
			got, err := ComputeLimits(tc.input, logger)
			require.NoError(t, err)
			assert.Equal(t, tc.input.ContextTokens, got.ContextTokens)
			assert.Equal(t, tc.input.TargetRatio, got.TargetRatio)
			assert.Equal(t, tc.input.TriggerRatio, got.TriggerRatio)
			assert.Equal(t, tc.wantReserve, got.ReserveTokens)
			assert.Equal(t, tc.wantSource, got.ReserveSource)
			assert.Equal(t, tc.wantTarget, got.TargetTokens)
			assert.Equal(t, tc.wantTrigger, got.TriggerTokens)
			assert.Equal(t, tc.wantInput, got.InputLimitTokens)
			assert.Equal(t, tc.wantEffective, got.EffectiveTriggerTokens)
			require.NoError(t, validateLimits(got))

			if !tc.wantWarning {
				assert.Empty(t, logs.All())
				return
			}
			entries := logs.FilterMessage("automatic generation reserve corrected").All()
			require.Len(t, entries, 1)
			fields := entries[0].ContextMap()
			assert.Equal(t, tc.input.Backend, fields["backend"])
			assert.Equal(t, int64(tc.input.ContextTokens), fields["capacity"])
			assert.Equal(t, int64(tc.wantTarget), fields["target"])
			assert.Equal(t, int64(tc.wantOriginal), fields["original_reserve"])
			assert.Equal(t, int64(tc.wantCorrected), fields["corrected_reserve"])
			reason, ok := fields["reason"].(string)
			require.True(t, ok)
			assert.NotEmpty(t, reason)
		})
	}
}

func TestComputeLimits_InvalidInputs(t *testing.T) {
	base := LimitInput{
		Backend: "primary", ContextTokens: 1000,
		TargetRatio: 0.50, TriggerRatio: 0.75,
	}
	cases := []struct {
		name   string
		mutate func(*LimitInput)
	}{
		{name: "zero context", mutate: func(in *LimitInput) { in.ContextTokens = 0 }},
		{name: "negative context", mutate: func(in *LimitInput) { in.ContextTokens = -1 }},
		{name: "target nan", mutate: func(in *LimitInput) { in.TargetRatio = math.NaN() }},
		{name: "target inf", mutate: func(in *LimitInput) { in.TargetRatio = math.Inf(1) }},
		{name: "target zero", mutate: func(in *LimitInput) { in.TargetRatio = 0 }},
		{name: "target one", mutate: func(in *LimitInput) { in.TargetRatio = 1 }},
		{name: "target above trigger", mutate: func(in *LimitInput) { in.TargetRatio = 0.75 }},
		{name: "trigger nan", mutate: func(in *LimitInput) { in.TriggerRatio = math.NaN() }},
		{name: "trigger inf", mutate: func(in *LimitInput) { in.TriggerRatio = math.Inf(1) }},
		{name: "trigger zero", mutate: func(in *LimitInput) { in.TriggerRatio = 0 }},
		{name: "trigger one", mutate: func(in *LimitInput) { in.TriggerRatio = 1 }},
		{name: "trigger not above target", mutate: func(in *LimitInput) { in.TriggerRatio = 0.50 }},
		{name: "negative explicit reserve", mutate: func(in *LimitInput) { in.GenerationReserve = -1 }},
		{name: "negative max tokens hint", mutate: func(in *LimitInput) { in.MaxTokensHint = -1 }},
		{
			name: "rounded target zero",
			mutate: func(in *LimitInput) {
				in.ContextTokens = 5
				in.TargetRatio = 0.10
			},
		},
		{
			name: "rounded target equals trigger",
			mutate: func(in *LimitInput) {
				in.ContextTokens = 3
				in.TargetRatio = 0.40
				in.TriggerRatio = 0.60
			},
		},
		{
			name: "explicit reserve violates target below trigger",
			mutate: func(in *LimitInput) {
				in.ContextTokens = 131072
				in.GenerationReserve = 65536
			},
		},
		{
			name: "explicit reserve above limit",
			mutate: func(in *LimitInput) {
				in.ContextTokens = 10
				in.GenerationReserve = 6
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			input := base
			tc.mutate(&input)
			logger, logs := observedLogger()
			_, err := ComputeLimits(input, logger)
			require.Error(t, err)
			assert.Empty(t, logs.All())
		})
	}
}

func TestLimits_BoundaryHelpers(t *testing.T) {
	limits := Limits{
		ContextTokens: 131072, TargetRatio: 0.50, TriggerRatio: 0.75,
		ReserveTokens: 16384, ReserveSource: ReserveExplicit,
		TargetTokens: 65536, TriggerTokens: 98304,
		InputLimitTokens: 114688, EffectiveTriggerTokens: 98304,
	}
	assert.False(t, limits.Triggered(98303))
	assert.True(t, limits.Triggered(98304))
	assert.True(t, limits.Triggered(98305))
	assert.True(t, limits.Fits(114688))
	assert.False(t, limits.Fits(114689))
}

func TestValidateLimits_RejectsInconsistentLimits(t *testing.T) {
	valid := Limits{
		ContextTokens: 1000, TargetRatio: 0.50, TriggerRatio: 0.75,
		ReserveTokens: 100, ReserveSource: ReserveExplicit,
		TargetTokens: 500, TriggerTokens: 750,
		InputLimitTokens: 900, EffectiveTriggerTokens: 750,
	}
	require.NoError(t, validateLimits(valid))

	cases := []struct {
		name   string
		mutate func(*Limits)
	}{
		{name: "zero context", mutate: func(l *Limits) { l.ContextTokens = 0 }},
		{name: "wrong target", mutate: func(l *Limits) { l.TargetTokens = 501 }},
		{name: "wrong trigger", mutate: func(l *Limits) { l.TriggerTokens = 749 }},
		{name: "wrong input limit", mutate: func(l *Limits) { l.InputLimitTokens = 901 }},
		{name: "wrong effective trigger", mutate: func(l *Limits) { l.EffectiveTriggerTokens = 749 }},
		{name: "zero reserve", mutate: func(l *Limits) { l.ReserveTokens = 0; l.InputLimitTokens = 1000; l.EffectiveTriggerTokens = 750 }},
		{name: "target at effective trigger", mutate: func(l *Limits) {
			l.TargetRatio = 0.75
			l.TriggerRatio = 0.80
			l.TargetTokens = 750
			l.TriggerTokens = 800
			l.EffectiveTriggerTokens = 750
		}},
		{name: "unknown reserve source", mutate: func(l *Limits) { l.ReserveSource = ReserveSource("other") }},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := valid
			tc.mutate(&got)
			assert.Error(t, validateLimits(got))
		})
	}
}
