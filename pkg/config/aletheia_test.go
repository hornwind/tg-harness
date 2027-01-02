package config

import (
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/spf13/viper"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zaptest/observer"
	"gopkg.in/yaml.v3"
)

func aletheiaWarnCount(obs *observer.ObservedLogs, key string) int {
	count := 0
	for _, entry := range warnEntries(obs) {
		if entry.ContextMap()["key"] == key && strings.Contains(entry.Message, "no longer supported") {
			count++
		}
	}
	return count
}

func cleanLegacyAletheiaEnv(t *testing.T) {
	t.Helper()
	t.Setenv("TG_BOT_ALETHEIA_MAX_ATTEMPTS", "")
	t.Setenv("TG_BOT_ALETHEIA_VERIFIER_THRESHOLD", "")
}

func intPtr(value int) *int {
	return &value
}

func TestAletheiaConfig_Defaults(t *testing.T) {
	defaults := DefaultAletheiaConfig()
	assert.True(t, defaults.Enabled)
	assert.Equal(t, 100, defaults.MaxSteps)
	assert.Nil(t, defaults.ValidationRetries)
	assert.Equal(t, "40m", defaults.Timeout)
	assert.Equal(t, "default", defaults.GeneratorBackend)
	assert.Equal(t, "default", defaults.VerifierBackend)
	assert.Equal(t, "default", defaults.ReviserBackend)
	assert.Empty(t, defaults.Instructions)
	assert.Equal(t, AletheiaPromptConfig{}, defaults.GeneratorPrompt)
	assert.Equal(t, AletheiaPromptConfig{}, defaults.VerifierPrompt)
	assert.Equal(t, AletheiaPromptConfig{}, defaults.ReviserPrompt)

	cleanLegacyAletheiaEnv(t)
	cfg, err := initConfigFromYAML(t, "tg_token: token\n")
	require.NoError(t, err)
	assert.Equal(t, defaults, cfg.Aletheia)

	v := viper.New()
	setDefaults(v)
	keys := v.AllKeys()
	for _, key := range []string{
		"aletheia.enabled",
		"aletheia.max_steps",
		"aletheia.timeout",
		"aletheia.generator_backend",
		"aletheia.verifier_backend",
		"aletheia.reviser_backend",
	} {
		assert.Contains(t, keys, key)
	}
	for _, key := range []string{
		"aletheia.validation_retries",
		"aletheia.max_attempts",
		"aletheia.verifier_threshold",
	} {
		assert.NotContains(t, keys, key)
		assert.False(t, v.IsSet(key), key)
	}
}

func TestAletheiaConfig_ProductionDecode(t *testing.T) {
	cleanLegacyAletheiaEnv(t)

	t.Run("full YAML decodes every field", func(t *testing.T) {
		cfg, err := initConfigFromYAML(t, `tg_token: token
aletheia:
  enabled: false
  max_steps: 37
  validation_retries: 3
  timeout: 1h30m
  generator_backend: gen-model
  verifier_backend: ver-model
  reviser_backend: rev-model
  instructions: shared guidance
  generator_prompt:
    base: generator base
    instructions: generator extra
  verifier_prompt:
    base: verifier base
    instructions: verifier extra
  reviser_prompt:
    base: reviser base
    instructions: reviser extra
`)
		require.NoError(t, err)
		want := AletheiaConfig{
			Enabled:           false,
			MaxSteps:          37,
			ValidationRetries: intPtr(3),
			Timeout:           "1h30m",
			GeneratorBackend:  "gen-model",
			VerifierBackend:   "ver-model",
			ReviserBackend:    "rev-model",
			Instructions:      "shared guidance",
			GeneratorPrompt:   AletheiaPromptConfig{Base: "generator base", Instructions: "generator extra"},
			VerifierPrompt:    AletheiaPromptConfig{Base: "verifier base", Instructions: "verifier extra"},
			ReviserPrompt:     AletheiaPromptConfig{Base: "reviser base", Instructions: "reviser extra"},
		}
		assert.Equal(t, want, cfg.Aletheia)
	})

	t.Run("omitted section yields defaults", func(t *testing.T) {
		cfg, err := initConfigFromYAML(t, "tg_token: token\n")
		require.NoError(t, err)
		assert.Equal(t, DefaultAletheiaConfig(), cfg.Aletheia)
	})

	t.Run("empty section yields defaults", func(t *testing.T) {
		cfg, err := initConfigFromYAML(t, "tg_token: token\naletheia: {}\n")
		require.NoError(t, err)
		assert.Equal(t, DefaultAletheiaConfig(), cfg.Aletheia)
	})

	t.Run("absent validation_retries stays nil", func(t *testing.T) {
		cfg, err := initConfigFromYAML(t, "tg_token: token\naletheia:\n  max_steps: 7\n")
		require.NoError(t, err)
		assert.Nil(t, cfg.Aletheia.ValidationRetries)
	})

	t.Run("explicit zero validation_retries yields non-nil pointer to zero", func(t *testing.T) {
		cfg, err := initConfigFromYAML(t, "tg_token: token\naletheia:\n  validation_retries: 0\n")
		require.NoError(t, err)
		require.NotNil(t, cfg.Aletheia.ValidationRetries)
		assert.Equal(t, 0, *cfg.Aletheia.ValidationRetries)
	})

	t.Run("explicit nonzero validation_retries decodes value", func(t *testing.T) {
		cfg, err := initConfigFromYAML(t, "tg_token: token\naletheia:\n  validation_retries: 3\n")
		require.NoError(t, err)
		require.NotNil(t, cfg.Aletheia.ValidationRetries)
		assert.Equal(t, 3, *cfg.Aletheia.ValidationRetries)
	})

	t.Run("raw YAML struct decode keeps pointer semantics", func(t *testing.T) {
		var absent Config
		require.NoError(t, yaml.Unmarshal([]byte("aletheia:\n  max_steps: 5\n"), &absent))
		assert.Nil(t, absent.Aletheia.ValidationRetries)

		var zero Config
		require.NoError(t, yaml.Unmarshal([]byte("aletheia:\n  validation_retries: 0\n"), &zero))
		require.NotNil(t, zero.Aletheia.ValidationRetries)
		assert.Equal(t, 0, *zero.Aletheia.ValidationRetries)

		var full Config
		require.NoError(t, yaml.Unmarshal([]byte(`aletheia:
  max_steps: 25
  validation_retries: 4
  timeout: 5m
  generator_prompt:
    base: custom base
    instructions: custom instructions
`), &full))
		assert.Equal(t, 25, full.Aletheia.MaxSteps)
		require.NotNil(t, full.Aletheia.ValidationRetries)
		assert.Equal(t, 4, *full.Aletheia.ValidationRetries)
		assert.Equal(t, "5m", full.Aletheia.Timeout)
		assert.Equal(t, AletheiaPromptConfig{Base: "custom base", Instructions: "custom instructions"}, full.Aletheia.GeneratorPrompt)
	})
}

func TestAletheiaConfig_Validation(t *testing.T) {
	cases := []struct {
		name    string
		mutate  func(a *AletheiaConfig)
		wantErr []string
	}{
		{
			name: "default config passes",
		},
		{
			name:    "max steps zero rejected",
			mutate:  func(a *AletheiaConfig) { a.MaxSteps = 0 },
			wantErr: []string{"aletheia.max_steps", "greater than 0", "got 0"},
		},
		{
			name:    "max steps negative rejected",
			mutate:  func(a *AletheiaConfig) { a.MaxSteps = -1 },
			wantErr: []string{"aletheia.max_steps", "greater than 0", "got -1"},
		},
		{
			name: "max steps rejected even when disabled",
			mutate: func(a *AletheiaConfig) {
				a.Enabled = false
				a.MaxSteps = 0
			},
			wantErr: []string{"aletheia.max_steps", "greater than 0"},
		},
		{
			name:    "negative validation retries rejected",
			mutate:  func(a *AletheiaConfig) { a.ValidationRetries = intPtr(-1) },
			wantErr: []string{"aletheia.validation_retries", "0 or greater", "got -1"},
		},
		{
			name:   "zero validation retries accepted",
			mutate: func(a *AletheiaConfig) { a.ValidationRetries = intPtr(0) },
		},
		{
			name:   "positive validation retries accepted",
			mutate: func(a *AletheiaConfig) { a.ValidationRetries = intPtr(3) },
		},
		{
			name:    "empty timeout rejected",
			mutate:  func(a *AletheiaConfig) { a.Timeout = "" },
			wantErr: []string{"aletheia.timeout", "positive duration", "empty"},
		},
		{
			name:    "unparseable timeout rejected",
			mutate:  func(a *AletheiaConfig) { a.Timeout = "invalid" },
			wantErr: []string{"aletheia.timeout", "positive duration", `got "invalid"`},
		},
		{
			name:    "unitless timeout rejected",
			mutate:  func(a *AletheiaConfig) { a.Timeout = "10" },
			wantErr: []string{"aletheia.timeout", "positive duration", `got "10"`},
		},
		{
			name:    "zero timeout rejected",
			mutate:  func(a *AletheiaConfig) { a.Timeout = "0s" },
			wantErr: []string{"aletheia.timeout", "greater than 0", `got "0s"`},
		},
		{
			name:    "negative timeout rejected",
			mutate:  func(a *AletheiaConfig) { a.Timeout = "-5s" },
			wantErr: []string{"aletheia.timeout", "greater than 0", `got "-5s"`},
		},
		{
			name:   "valid timeout accepted",
			mutate: func(a *AletheiaConfig) { a.Timeout = "40m" },
		},
		{
			name:   "fractional timeout accepted",
			mutate: func(a *AletheiaConfig) { a.Timeout = "1.5s" },
		},
		{
			name:   "compound timeout accepted",
			mutate: func(a *AletheiaConfig) { a.Timeout = "1h30m" },
		},
		{
			name:    "whitespace-only generator prompt base rejected",
			mutate:  func(a *AletheiaConfig) { a.GeneratorPrompt.Base = " \t\n" },
			wantErr: []string{"aletheia.generator_prompt.base", "whitespace-only", "built-in prompt"},
		},
		{
			name:    "whitespace-only verifier prompt base rejected",
			mutate:  func(a *AletheiaConfig) { a.VerifierPrompt.Base = "  " },
			wantErr: []string{"aletheia.verifier_prompt.base", "whitespace-only", "built-in prompt"},
		},
		{
			name:    "whitespace-only reviser prompt base rejected",
			mutate:  func(a *AletheiaConfig) { a.ReviserPrompt.Base = "\t" },
			wantErr: []string{"aletheia.reviser_prompt.base", "whitespace-only", "built-in prompt"},
		},
		{
			name: "whitespace-only instructions accepted",
			mutate: func(a *AletheiaConfig) {
				a.Instructions = "   "
				a.GeneratorPrompt = AletheiaPromptConfig{Base: "", Instructions: "  "}
				a.VerifierPrompt = AletheiaPromptConfig{Base: "", Instructions: "\n"}
				a.ReviserPrompt = AletheiaPromptConfig{Base: "", Instructions: " \t "}
			},
		},
		{
			name: "empty generator backend rejected when enabled",
			mutate: func(a *AletheiaConfig) {
				a.GeneratorBackend = ""
				a.VerifierBackend = ""
				a.ReviserBackend = ""
			},
			wantErr: []string{"aletheia.generator_backend", "must not be empty", "models[].name"},
		},
		{
			name: "empty backend names accepted when disabled",
			mutate: func(a *AletheiaConfig) {
				a.Enabled = false
				a.GeneratorBackend = ""
				a.VerifierBackend = ""
				a.ReviserBackend = ""
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := minimalValidConfig()
			if tc.mutate != nil {
				tc.mutate(&cfg.Aletheia)
			}
			err := cfg.validate()
			if len(tc.wantErr) == 0 {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			for _, want := range tc.wantErr {
				assert.Contains(t, err.Error(), want)
			}
		})
	}
}

func TestAletheiaConfig_BackendNameValidation(t *testing.T) {
	cases := []struct {
		name    string
		models  []string
		mutate  func(a *AletheiaConfig)
		wantErr []string
	}{
		{
			name:   "configured model names accepted for every role",
			models: []string{"gen-model", "ver-model", "rev-model"},
			mutate: func(a *AletheiaConfig) {
				a.GeneratorBackend = "gen-model"
				a.VerifierBackend = "ver-model"
				a.ReviserBackend = "rev-model"
			},
		},
		{
			name: "implicit default alias accepted",
			mutate: func(a *AletheiaConfig) {
				a.GeneratorBackend = "default"
				a.VerifierBackend = "default"
				a.ReviserBackend = "default"
			},
		},
		{
			name:   "empty and whitespace verifier and reviser inherit generator",
			models: []string{"gen-model"},
			mutate: func(a *AletheiaConfig) {
				a.GeneratorBackend = "gen-model"
				a.VerifierBackend = ""
				a.ReviserBackend = "   "
			},
		},
		{
			name:    "unknown generator backend rejected when enabled",
			models:  []string{"gen-model"},
			mutate:  func(a *AletheiaConfig) { a.GeneratorBackend = "missing-gen" },
			wantErr: []string{"aletheia.generator_backend", `"missing-gen"`, "does not name a configured model"},
		},
		{
			name:   "unknown verifier backend rejected when enabled",
			models: []string{"gen-model"},
			mutate: func(a *AletheiaConfig) {
				a.GeneratorBackend = "gen-model"
				a.VerifierBackend = "missing-ver"
			},
			wantErr: []string{"aletheia.verifier_backend", `"missing-ver"`, "does not name a configured model"},
		},
		{
			name:   "unknown reviser backend rejected when enabled",
			models: []string{"gen-model"},
			mutate: func(a *AletheiaConfig) {
				a.GeneratorBackend = "gen-model"
				a.ReviserBackend = "missing-rev"
			},
			wantErr: []string{"aletheia.reviser_backend", `"missing-rev"`, "does not name a configured model"},
		},
		{
			name:    "whitespace-only generator backend rejected",
			models:  []string{"gen-model"},
			mutate:  func(a *AletheiaConfig) { a.GeneratorBackend = "  " },
			wantErr: []string{"aletheia.generator_backend", "must not be empty"},
		},
		{
			name:    "padded backend name rejected",
			models:  []string{"gen-model"},
			mutate:  func(a *AletheiaConfig) { a.GeneratorBackend = " gen-model " },
			wantErr: []string{"aletheia.generator_backend", "does not name a configured model"},
		},
		{
			name:   "unknown backend names accepted when disabled",
			models: []string{"gen-model"},
			mutate: func(a *AletheiaConfig) {
				a.Enabled = false
				a.GeneratorBackend = "missing-gen"
				a.VerifierBackend = "missing-ver"
				a.ReviserBackend = "missing-rev"
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			cfg := minimalValidConfig()
			cfg.Models = make([]ModelConfig, len(tc.models))
			for i, name := range tc.models {
				cfg.Models[i] = ModelConfig{Name: name}
			}
			if tc.mutate != nil {
				tc.mutate(&cfg.Aletheia)
			}
			err := cfg.validate()
			if len(tc.wantErr) == 0 {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			for _, want := range tc.wantErr {
				assert.Contains(t, err.Error(), want)
			}
		})
	}
}

func TestAletheiaConfig_GetTimeout(t *testing.T) {
	valid := []struct {
		timeout string
		want    time.Duration
	}{
		{timeout: "40m", want: 40 * time.Minute},
		{timeout: "500ms", want: 500 * time.Millisecond},
		{timeout: "600s", want: 600 * time.Second},
		{timeout: "1h30m", want: 90 * time.Minute},
		{timeout: "24h", want: 24 * time.Hour},
	}
	for _, tc := range valid {
		t.Run(tc.timeout, func(t *testing.T) {
			cfg := &AletheiaConfig{Timeout: tc.timeout}
			got, err := cfg.GetTimeout()
			require.NoError(t, err)
			assert.Equal(t, tc.want, got)
		})
	}

	invalid := []string{"", "invalid", "10", "10x", "0s", "-5s"}
	for _, timeout := range invalid {
		t.Run(fmt.Sprintf("invalid %q", timeout), func(t *testing.T) {
			cfg := &AletheiaConfig{Timeout: timeout}
			_, err := cfg.GetTimeout()
			require.Error(t, err)
			assert.Contains(t, err.Error(), "aletheia.timeout")
		})
	}
}

func TestAletheiaLegacyKeyWarnings(t *testing.T) {
	cleanLegacyAletheiaEnv(t)
	const baseYAML = "tg_token: token\n"

	cases := []struct {
		name      string
		yaml      string
		env       map[string]string
		wantWarns map[string]int
		want      AletheiaConfig
	}{
		{
			name: "absent section uses defaults with no warnings",
			yaml: baseYAML,
			want: DefaultAletheiaConfig(),
		},
		{
			name: "new keys only produce no warnings",
			yaml: "tg_token: token\naletheia:\n  enabled: false\n  max_steps: 42\n  timeout: 15m\n",
			want: func() AletheiaConfig {
				want := DefaultAletheiaConfig()
				want.Enabled = false
				want.MaxSteps = 42
				want.Timeout = "15m"
				return want
			}(),
		},
		{
			name:      "file max_attempts warns once and is ignored",
			yaml:      "tg_token: token\naletheia:\n  max_attempts: 9137\n",
			wantWarns: map[string]int{"aletheia.max_attempts": 1},
			want:      DefaultAletheiaConfig(),
		},
		{
			name:      "file verifier_threshold warns once and is ignored",
			yaml:      "tg_token: token\naletheia:\n  verifier_threshold: 0.371\n",
			wantWarns: map[string]int{"aletheia.verifier_threshold": 1},
			want:      DefaultAletheiaConfig(),
		},
		{
			name: "both legacy keys in file warn once each",
			yaml: "tg_token: token\naletheia:\n  max_attempts: 9137\n  verifier_threshold: 0.371\n",
			wantWarns: map[string]int{
				"aletheia.max_attempts":       1,
				"aletheia.verifier_threshold": 1,
			},
			want: DefaultAletheiaConfig(),
		},
		{
			name: "dotted env max attempts warns once",
			yaml: baseYAML,
			env: map[string]string{
				"TG_BOT_ALETHEIA.MAX_ATTEMPTS": "9137",
			},
			wantWarns: map[string]int{"aletheia.max_attempts": 1},
			want:      DefaultAletheiaConfig(),
		},
		{
			name: "dotted env verifier threshold warns once",
			yaml: baseYAML,
			env: map[string]string{
				"TG_BOT_ALETHEIA.VERIFIER_THRESHOLD": "0.371",
			},
			wantWarns: map[string]int{"aletheia.verifier_threshold": 1},
			want:      DefaultAletheiaConfig(),
		},
		{
			name: "flat env max attempts warns once",
			yaml: baseYAML,
			env: map[string]string{
				"TG_BOT_ALETHEIA_MAX_ATTEMPTS": "9137",
			},
			wantWarns: map[string]int{"aletheia.max_attempts": 1},
			want:      DefaultAletheiaConfig(),
		},
		{
			name: "flat env verifier threshold warns once",
			yaml: baseYAML,
			env: map[string]string{
				"TG_BOT_ALETHEIA_VERIFIER_THRESHOLD": "0.371",
			},
			wantWarns: map[string]int{"aletheia.verifier_threshold": 1},
			want:      DefaultAletheiaConfig(),
		},
		{
			name: "same key in file and flat env warns once",
			yaml: "tg_token: token\naletheia:\n  max_attempts: 9137\n",
			env: map[string]string{
				"TG_BOT_ALETHEIA_MAX_ATTEMPTS": "9137",
			},
			wantWarns: map[string]int{"aletheia.max_attempts": 1},
			want:      DefaultAletheiaConfig(),
		},
		{
			name: "legacy keys ignored while explicit new keys apply",
			yaml: "tg_token: token\naletheia:\n  max_attempts: 9137\n  verifier_threshold: 0.371\n  max_steps: 42\n  validation_retries: 3\n",
			wantWarns: map[string]int{
				"aletheia.max_attempts":       1,
				"aletheia.verifier_threshold": 1,
			},
			want: func() AletheiaConfig {
				want := DefaultAletheiaConfig()
				want.MaxSteps = 42
				want.ValidationRetries = intPtr(3)
				return want
			}(),
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for key, value := range tc.env {
				t.Setenv(key, value)
			}
			obs := captureConfigLogs(t)
			cfg, err := initConfigFromYAML(t, tc.yaml)
			require.NoError(t, err)

			assert.Equal(t, tc.want, cfg.Aletheia)
			for _, key := range []string{"aletheia.max_attempts", "aletheia.verifier_threshold"} {
				assert.Equal(t, tc.wantWarns[key], aletheiaWarnCount(obs, key), key)
			}
			if len(tc.wantWarns) == 0 {
				assert.Empty(t, warnEntries(obs))
			}
			for _, entry := range warnEntries(obs) {
				fields := entry.ContextMap()
				key, _ := fields["key"].(string)
				switch key {
				case "aletheia.max_attempts":
					assert.Contains(t, entry.Message, "no longer supported")
					assert.Contains(t, entry.Message, "ignored")
					assert.Contains(t, entry.Message, "aletheia.max_steps")
					assert.Contains(t, entry.Message, "aletheia.validation_retries")
					assert.NotContains(t, entry.Message, "9137")
				case "aletheia.verifier_threshold":
					assert.Contains(t, entry.Message, "no longer supported")
					assert.Contains(t, entry.Message, "ignored")
					assert.Contains(t, entry.Message, "approve")
					assert.Contains(t, entry.Message, "revise")
					assert.Contains(t, entry.Message, "restart")
					assert.Contains(t, entry.Message, "inconclusive")
					assert.NotContains(t, entry.Message, "0.371")
				default:
					t.Errorf("unexpected warning key %q", key)
				}
				for _, value := range fields {
					assert.NotContains(t, fmt.Sprint(value), "9137")
					assert.NotContains(t, fmt.Sprint(value), "0.371")
				}
			}
		})
	}

	t.Run("warns without leaking configured values or secrets", func(t *testing.T) {
		obs := captureConfigLogs(t)
		_, err := initConfigFromYAML(t, `tg_token: SECRET-TOKEN-CANARY
openai_api_key: SECRET-OPENAI-CANARY
aletheia:
  max_attempts: 9137
  verifier_threshold: 0.371
`)
		require.NoError(t, err)
		require.Equal(t, 1, aletheiaWarnCount(obs, "aletheia.max_attempts"))
		require.Equal(t, 1, aletheiaWarnCount(obs, "aletheia.verifier_threshold"))
		for _, entry := range obs.All() {
			for _, canary := range []string{"SECRET-TOKEN-CANARY", "SECRET-OPENAI-CANARY", "9137", "0.371"} {
				assert.NotContains(t, entry.Message, canary)
				for _, value := range entry.ContextMap() {
					assert.NotContains(t, fmt.Sprint(value), canary)
				}
			}
		}
	})
}

func TestAletheiaLegacyWarningBeforeFailure(t *testing.T) {
	cleanLegacyAletheiaEnv(t)
	obs := captureConfigLogs(t)
	_, err := initConfigFromYAML(t, "tg_token: token\naletheia:\n  max_attempts: 9137\n  max_steps: 0\n")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "aletheia.max_steps")
	assert.Equal(t, 1, aletheiaWarnCount(obs, "aletheia.max_attempts"))
}

func TestAletheiaEnvBindings(t *testing.T) {
	cleanLegacyAletheiaEnv(t)
	const baseYAML = `tg_token: token
models:
  - name: gen-env
    model: "m1"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
    context_length: 128000
  - name: ver-env
    model: "m2"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
    context_length: 128000
  - name: rev-env
    model: "m3"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
    context_length: 128000
`

	t.Run("absent validation retries stays nil", func(t *testing.T) {
		cfg, err := initConfigFromYAML(t, baseYAML)
		require.NoError(t, err)
		assert.Nil(t, cfg.Aletheia.ValidationRetries)
	})

	cases := []struct {
		name   string
		yaml   string
		env    map[string]string
		verify func(t *testing.T, a *AletheiaConfig)
	}{
		{
			name: "enabled false",
			env:  map[string]string{"TG_BOT_ALETHEIA_ENABLED": "false"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.False(t, a.Enabled)
			},
		},
		{
			name: "max steps",
			env:  map[string]string{"TG_BOT_ALETHEIA_MAX_STEPS": "7"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.Equal(t, 7, a.MaxSteps)
			},
		},
		{
			name: "validation retries zero",
			env:  map[string]string{"TG_BOT_ALETHEIA_VALIDATION_RETRIES": "0"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				require.NotNil(t, a.ValidationRetries)
				assert.Equal(t, 0, *a.ValidationRetries)
			},
		},
		{
			name: "validation retries nonzero",
			env:  map[string]string{"TG_BOT_ALETHEIA_VALIDATION_RETRIES": "4"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				require.NotNil(t, a.ValidationRetries)
				assert.Equal(t, 4, *a.ValidationRetries)
			},
		},
		{
			name: "timeout",
			env:  map[string]string{"TG_BOT_ALETHEIA_TIMEOUT": "5m"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.Equal(t, "5m", a.Timeout)
			},
		},
		{
			name: "generator backend",
			env:  map[string]string{"TG_BOT_ALETHEIA_GENERATOR_BACKEND": "gen-env"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.Equal(t, "gen-env", a.GeneratorBackend)
			},
		},
		{
			name: "verifier backend",
			env:  map[string]string{"TG_BOT_ALETHEIA_VERIFIER_BACKEND": "ver-env"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.Equal(t, "ver-env", a.VerifierBackend)
			},
		},
		{
			name: "reviser backend",
			env:  map[string]string{"TG_BOT_ALETHEIA_REVISER_BACKEND": "rev-env"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.Equal(t, "rev-env", a.ReviserBackend)
			},
		},
		{
			name: "shared instructions",
			env:  map[string]string{"TG_BOT_ALETHEIA_INSTRUCTIONS": "shared env instructions"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.Equal(t, "shared env instructions", a.Instructions)
			},
		},
		{
			name: "generator prompt base",
			env:  map[string]string{"TG_BOT_ALETHEIA_GENERATOR_PROMPT_BASE": "generator base env"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.Equal(t, "generator base env", a.GeneratorPrompt.Base)
			},
		},
		{
			name: "generator prompt instructions",
			env:  map[string]string{"TG_BOT_ALETHEIA_GENERATOR_PROMPT_INSTRUCTIONS": "generator extra env"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.Equal(t, "generator extra env", a.GeneratorPrompt.Instructions)
			},
		},
		{
			name: "verifier prompt base",
			env:  map[string]string{"TG_BOT_ALETHEIA_VERIFIER_PROMPT_BASE": "verifier base env"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.Equal(t, "verifier base env", a.VerifierPrompt.Base)
			},
		},
		{
			name: "verifier prompt instructions",
			env:  map[string]string{"TG_BOT_ALETHEIA_VERIFIER_PROMPT_INSTRUCTIONS": "verifier extra env"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.Equal(t, "verifier extra env", a.VerifierPrompt.Instructions)
			},
		},
		{
			name: "reviser prompt base",
			env:  map[string]string{"TG_BOT_ALETHEIA_REVISER_PROMPT_BASE": "reviser base env"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.Equal(t, "reviser base env", a.ReviserPrompt.Base)
			},
		},
		{
			name: "reviser prompt instructions",
			env:  map[string]string{"TG_BOT_ALETHEIA_REVISER_PROMPT_INSTRUCTIONS": "reviser extra env"},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.Equal(t, "reviser extra env", a.ReviserPrompt.Instructions)
			},
		},
		{
			name: "empty env value falls back to YAML",
			yaml: "tg_token: token\naletheia:\n  max_steps: 12\n",
			env:  map[string]string{"TG_BOT_ALETHEIA_MAX_STEPS": ""},
			verify: func(t *testing.T, a *AletheiaConfig) {
				assert.Equal(t, 12, a.MaxSteps)
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			for key, value := range tc.env {
				t.Setenv(key, value)
			}
			yamlContent := tc.yaml
			if yamlContent == "" {
				yamlContent = baseYAML
			}
			cfg, err := initConfigFromYAML(t, yamlContent)
			require.NoError(t, err)
			tc.verify(t, &cfg.Aletheia)
		})
	}

	t.Run("whitespace-only prompt base env fails validation", func(t *testing.T) {
		t.Setenv("TG_BOT_ALETHEIA_GENERATOR_PROMPT_BASE", "   ")
		_, err := initConfigFromYAML(t, baseYAML)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "aletheia.generator_prompt.base")
	})
}

func TestConfigString_Aletheia(t *testing.T) {
	t.Run("default config dumps exact section", func(t *testing.T) {
		cfg := &Config{Aletheia: DefaultAletheiaConfig()}
		want := `Aletheia:
  Enabled: true
  MaxSteps: 100
  ValidationRetries: default
  Timeout: 40m
  GeneratorBackend: default
  VerifierBackend: default
  ReviserBackend: default
  InstructionsConfigured: false
  GeneratorPromptConfigured: false
  VerifierPromptConfigured: false
  ReviserPromptConfigured: false
`
		assert.Contains(t, cfg.String(), want)
	})

	t.Run("explicit values show retries and configured flags without text", func(t *testing.T) {
		retries := 0
		cfg := &Config{Aletheia: AletheiaConfig{
			Enabled:           true,
			MaxSteps:          25,
			ValidationRetries: &retries,
			Timeout:           "5m",
			GeneratorBackend:  "gen",
			VerifierBackend:   "ver",
			ReviserBackend:    "rev",
			Instructions:      "CANARY-SHARED-INSTRUCTION",
			GeneratorPrompt:   AletheiaPromptConfig{Base: "CANARY-GENERATOR-BASE", Instructions: "CANARY-GENERATOR-INSTRUCTIONS"},
			VerifierPrompt:    AletheiaPromptConfig{Base: "CANARY-VERIFIER-BASE", Instructions: "CANARY-VERIFIER-INSTRUCTIONS"},
			ReviserPrompt:     AletheiaPromptConfig{Base: "CANARY-REVISER-BASE", Instructions: "CANARY-REVISER-INSTRUCTIONS"},
		}}
		want := `Aletheia:
  Enabled: true
  MaxSteps: 25
  ValidationRetries: 0
  Timeout: 5m
  GeneratorBackend: gen
  VerifierBackend: ver
  ReviserBackend: rev
  InstructionsConfigured: true
  GeneratorPromptConfigured: true
  VerifierPromptConfigured: true
  ReviserPromptConfigured: true
`
		out := cfg.String()
		assert.Contains(t, out, want)
		assert.NotContains(t, out, "CANARY")
	})

	t.Run("zero-value Aletheia section", func(t *testing.T) {
		cfg := &Config{Aletheia: AletheiaConfig{}}
		want := fmt.Sprintf("%s\n", strings.Join([]string{
			"Aletheia:",
			"  Enabled: false",
			"  MaxSteps: 0",
			"  ValidationRetries: default",
			"  Timeout: ",
			"  GeneratorBackend: ",
			"  VerifierBackend: ",
			"  ReviserBackend: ",
			"  InstructionsConfigured: false",
			"  GeneratorPromptConfigured: false",
			"  VerifierPromptConfigured: false",
			"  ReviserPromptConfigured: false",
		}, "\n"))
		assert.Contains(t, cfg.String(), want)
	})
}
