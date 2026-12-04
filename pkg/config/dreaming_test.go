package config

import (
	"strings"
	"testing"
	"time"

	"github.com/spf13/viper"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/models"
)

// dreamingWarnMessages are the exact non-fatal warning texts pinning the
// config-load behavior; presence is asserted through the captured logs.
const (
	dreamingCronDisabledWarnMsg = "dreaming jobs are configured but cron_tasks.enabled is false; dreaming registration is skipped and dreaming stays disabled"
	dreamingEmptyPromptWarnMsg  = "context_compaction_prompt is empty while dreaming is enabled; the dreaming tail summary will use the documented fallback prompt"
	dreamingContextLengthMsg    = "dreaming word budget's conservative token estimate exceeds the summarization backend's declared context_length; the estimate is advisory only and bounds nothing"
)

// dreamingTestConfig returns a valid config with one dreaming job, cron
// enabled or not, a non-empty compaction prompt, and one chat-purpose model
// plus one summarization-purpose model with a generous context length so no
// warning fires on the base fixture.
func dreamingTestConfig(cronEnabled bool) *Config {
	return &Config{
		ContextCompactionPrompt: "summarize the conversation",
		CronTasks:               CronTasksConfig{Enabled: cronEnabled},
		Dreaming: DreamingConfig{
			Jobs: []DreamingJobConfig{
				{ChatID: "123456789", Schedule: "TZ=UTC 0 3 * * *"},
			},
		},
		Models: []ModelConfig{
			{Name: "main", Purpose: models.ModelPurposeChat, ContextLength: 32000},
			{Name: "sum", Purpose: models.ModelPurposeSummarization, ContextLength: 1000000},
		},
	}
}

func TestDreamingConfigDefaults(t *testing.T) {
	cfg := DefaultDreamingConfig()
	assert.Equal(t, "", cfg.Model)
	assert.Equal(t, 100000, cfg.WordBudget)
	assert.Equal(t, "2h", cfg.RunTimeout)
	assert.Equal(t, 64, cfg.GraphAgentMaxIterations)
	assert.Equal(t, "./dreaming_buffer", cfg.BufferDir)
	assert.Empty(t, cfg.Jobs)

	// The string default and the duration default must stay equivalent.
	parsedDefault, err := time.ParseDuration(cfg.RunTimeout)
	require.NoError(t, err)
	assert.Equal(t, dreamingDefaultRunTimeout, parsedDefault)

	acc := defaultConfig.GetDreamingConfig()
	assert.Equal(t, defaultConfig.Dreaming, *acc)

	// Zero-value programmatic sections resolve to the same defaults at read
	// time; unparsable values surface the parse error instead.
	zero := &DreamingConfig{}
	timeout, err := zero.GetRunTimeout()
	require.NoError(t, err)
	assert.Equal(t, 2*time.Hour, timeout)
	_, err = (&DreamingConfig{RunTimeout: "not-a-duration"}).GetRunTimeout()
	require.Error(t, err)

	assert.Equal(t, 100000, zero.effectiveWordBudget())
	assert.Equal(t, 250000, (&DreamingConfig{WordBudget: 250000}).effectiveWordBudget())
}

func TestDreamingConfigRejectsMalformedJobs(t *testing.T) {
	validJob := DreamingJobConfig{ChatID: "123456789", Schedule: "TZ=UTC 0 3 * * *"}

	tests := []struct {
		name    string
		mutate  func(*Config)
		wantErr string
	}{
		{
			name:    "valid job passes",
			mutate:  func(c *Config) {},
			wantErr: "",
		},
		{
			name:    "unparsable cron expression",
			mutate:  func(c *Config) { c.Dreaming.Jobs[0].Schedule = "TZ=UTC not-a-cron" },
			wantErr: "is not a valid 5-field cron expression",
		},
		{
			name:    "schedule without explicit timezone",
			mutate:  func(c *Config) { c.Dreaming.Jobs[0].Schedule = "0 3 * * *" },
			wantErr: "must start with an explicit TZ= or CRON_TZ= timezone",
		},
		{
			name:    "unknown timezone name",
			mutate:  func(c *Config) { c.Dreaming.Jobs[0].Schedule = "TZ=Not/AZone 0 3 * * *" },
			wantErr: "is not a valid 5-field cron expression",
		},
		{
			name:    "missing chat id",
			mutate:  func(c *Config) { c.Dreaming.Jobs[0].ChatID = "" },
			wantErr: "chat_id is required",
		},
		{
			name:    "zero chat id",
			mutate:  func(c *Config) { c.Dreaming.Jobs[0].ChatID = "0" },
			wantErr: "must be a nonzero Telegram chat ID",
		},
		{
			name:    "prefixed chat id",
			mutate:  func(c *Config) { c.Dreaming.Jobs[0].ChatID = "chat_123456789" },
			wantErr: "is not a canonical decimal int64",
		},
		{
			name:    "leading-zero chat id",
			mutate:  func(c *Config) { c.Dreaming.Jobs[0].ChatID = "0123456789" },
			wantErr: "is not a canonical decimal int64",
		},
		{
			name:    "whitespace-padded chat id",
			mutate:  func(c *Config) { c.Dreaming.Jobs[0].ChatID = " 123456789" },
			wantErr: "is not a canonical decimal int64",
		},
		{
			name:    "plus-signed chat id",
			mutate:  func(c *Config) { c.Dreaming.Jobs[0].ChatID = "+123456789" },
			wantErr: "is not a canonical decimal int64",
		},
		{
			name: "duplicate chat id",
			mutate: func(c *Config) {
				c.Dreaming.Jobs = append(c.Dreaming.Jobs, validJob)
			},
			wantErr: "duplicates an earlier dreaming job",
		},
		{
			name:    "missing schedule",
			mutate:  func(c *Config) { c.Dreaming.Jobs[0].Schedule = "" },
			wantErr: "schedule is required",
		},
		{
			name:    "unresolvable model reference",
			mutate:  func(c *Config) { c.Dreaming.Model = "nope" },
			wantErr: "does not name a configured model",
		},
		{
			name: "default alias without models",
			mutate: func(c *Config) {
				c.Dreaming.Model = "default"
				c.Models = nil
			},
			wantErr: "cannot use the \"default\" alias because no models are configured",
		},
		{
			name:    "unparsable run timeout",
			mutate:  func(c *Config) { c.Dreaming.RunTimeout = "garbage" },
			wantErr: "is not a valid duration",
		},
		{
			name:    "non-positive run timeout",
			mutate:  func(c *Config) { c.Dreaming.RunTimeout = "-1h" },
			wantErr: "must be a positive duration",
		},
		{
			name:    "negative word budget",
			mutate:  func(c *Config) { c.Dreaming.WordBudget = -1 },
			wantErr: "word_budget must not be negative",
		},
		{
			name:    "negative graph iteration cap",
			mutate:  func(c *Config) { c.Dreaming.GraphAgentMaxIterations = -1 },
			wantErr: "graph_agent_max_iterations must not be negative",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := dreamingTestConfig(true)
			tc.mutate(cfg)

			err := cfg.validateDreaming()

			if tc.wantErr == "" {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			assert.Contains(t, err.Error(), tc.wantErr)
		})
	}
}

func TestDreamingConfigCronEnabledCrossCheckWarns(t *testing.T) {
	tests := []struct {
		name        string
		cronEnabled bool
		jobs        int
		wantWarn    bool
	}{
		{name: "jobs without cron enabled warns", cronEnabled: false, jobs: 1, wantWarn: true},
		{name: "jobs with cron enabled does not warn", cronEnabled: true, jobs: 1, wantWarn: false},
		{name: "no jobs without cron enabled does not warn", cronEnabled: false, jobs: 0, wantWarn: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			obs := captureConfigLogs(t)
			cfg := dreamingTestConfig(tc.cronEnabled)
			if tc.jobs == 0 {
				cfg.Dreaming.Jobs = nil
			}

			require.NoError(t, cfg.validateDreaming())

			assert.Equal(t, tc.wantWarn, dreamingSawWarn(t, obs, dreamingCronDisabledWarnMsg))
		})
	}
}

func TestDreamingConfigEmptyPromptWarning(t *testing.T) {
	tests := []struct {
		name        string
		cronEnabled bool
		jobs        int
		prompt      string
		wantWarn    bool
	}{
		{name: "enabled dreaming with empty prompt warns", cronEnabled: true, jobs: 1, prompt: "", wantWarn: true},
		{name: "enabled dreaming with configured prompt does not warn", cronEnabled: true, jobs: 1, prompt: "summarize", wantWarn: false},
		{name: "cron disabled with empty prompt does not duplicate the warning", cronEnabled: false, jobs: 1, prompt: "", wantWarn: false},
		{name: "no jobs with empty prompt does not warn", cronEnabled: true, jobs: 0, prompt: "", wantWarn: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			obs := captureConfigLogs(t)
			cfg := dreamingTestConfig(tc.cronEnabled)
			cfg.ContextCompactionPrompt = tc.prompt
			if tc.jobs == 0 {
				cfg.Dreaming.Jobs = nil
			}

			require.NoError(t, cfg.validateDreaming())

			assert.Equal(t, tc.wantWarn, dreamingSawWarn(t, obs, dreamingEmptyPromptWarnMsg))
		})
	}
}

func TestDreamingConfigContextLengthWarning(t *testing.T) {
	tests := []struct {
		name         string
		cronEnabled  bool
		jobs         int
		wordBudget   int
		sumCtxLength int
		wantWarn     bool
	}{
		{name: "default budget over short summarization window warns", cronEnabled: true, jobs: 1, wordBudget: 0, sumCtxLength: 100000, wantWarn: true},
		{name: "estimate within window does not warn", cronEnabled: true, jobs: 1, wordBudget: 10000, sumCtxLength: 50000, wantWarn: false},
		{name: "estimate exactly at the window does not warn", cronEnabled: true, jobs: 1, wordBudget: 25000, sumCtxLength: 50000, wantWarn: false},
		{name: "undeclared context length does not warn", cronEnabled: true, jobs: 1, wordBudget: 0, sumCtxLength: 0, wantWarn: false},
		{name: "cron disabled does not warn", cronEnabled: false, jobs: 1, wordBudget: 0, sumCtxLength: 100000, wantWarn: false},
		{name: "no jobs does not warn", cronEnabled: true, jobs: 0, wordBudget: 0, sumCtxLength: 100000, wantWarn: false},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			obs := captureConfigLogs(t)
			cfg := dreamingTestConfig(tc.cronEnabled)
			cfg.Dreaming.WordBudget = tc.wordBudget
			if tc.jobs == 0 {
				cfg.Dreaming.Jobs = nil
			}
			cfg.Models[1].ContextLength = tc.sumCtxLength

			require.NoError(t, cfg.validateDreaming())

			assert.Equal(t, tc.wantWarn, dreamingSawWarn(t, obs, dreamingContextLengthMsg))
		})
	}
}

func TestDreamingJobNameEncoding(t *testing.T) {
	assert.Equal(t, "dreaming:123456789", DreamingJobName("123456789"))
	assert.Equal(t, "dreaming:-1001234567890", DreamingJobName("-1001234567890"))

	// Deterministic: the same chat ID always yields the same discriminator.
	assert.Equal(t, DreamingJobName("123456789"), DreamingJobName("123456789"))
}

// loadDreamingYAML drives the full production decode sequence (viper
// defaults + whole-struct decode) on the given YAML, so file-key spelling
// and defaults application are exercised exactly as at startup.
func loadDreamingYAML(t *testing.T, yamlStr string) *Config {
	t.Helper()
	v := viper.New()
	v.SetConfigType("yaml")
	require.NoError(t, bindEnvironment(v))
	require.NoError(t, v.ReadConfig(strings.NewReader(yamlStr)))
	setDefaults(v)
	cfg := &Config{}
	require.NoError(t, loadFromViper(v, cfg))
	require.NoError(t, v.Unmarshal(cfg))
	return cfg
}

func TestDreamingConfigViperLoad(t *testing.T) {
	t.Run("file values decode through the production sequence", func(t *testing.T) {
		cfg := loadDreamingYAML(t, `
models:
  - name: "main-model"
    model: "m1"
    url: "https://api.example.com/v1"
    api_key: "sk-test"
dreaming:
  model: "main-model"
  word_budget: 50000
  run_timeout: "90m"
  graph_agent_max_iterations: 32
  buffer_dir: "/var/dreaming"
  jobs:
    - chat_id: "123456789"
      schedule: "TZ=Europe/Moscow 0 3 * * *"
`)
		d := cfg.GetDreamingConfig()
		assert.Equal(t, "main-model", d.Model)
		assert.Equal(t, 50000, d.WordBudget)
		assert.Equal(t, "90m", d.RunTimeout)
		assert.Equal(t, 32, d.GraphAgentMaxIterations)
		assert.Equal(t, "/var/dreaming", d.BufferDir)
		require.Len(t, d.Jobs, 1)
		assert.Equal(t, "123456789", d.Jobs[0].ChatID)
		assert.Equal(t, "TZ=Europe/Moscow 0 3 * * *", d.Jobs[0].Schedule)
		require.NoError(t, cfg.validateDreaming())
	})

	t.Run("absent section resolves to defaults with no jobs", func(t *testing.T) {
		cfg := loadDreamingYAML(t, "log_level: \"debug\"\n")
		d := cfg.GetDreamingConfig()
		assert.Equal(t, DefaultDreamingConfig(), *d)
		require.NoError(t, cfg.validateDreaming())
	})
}

// dreamingSawWarn reports whether the exact warning message was logged.
func dreamingSawWarn(t *testing.T, obs *observer.ObservedLogs, message string) bool {
	t.Helper()
	for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
		if e.Message == message {
			return true
		}
	}
	return false
}

// dreamingWarnField returns the logged value of a typed field on the exact
// warning message, or nil when the message was not logged.
func dreamingWarnField(t *testing.T, obs *observer.ObservedLogs, message, key string) any {
	t.Helper()
	for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
		if e.Message == message {
			return e.ContextMap()[key]
		}
	}
	return nil
}

func TestDreamingConfigContextLengthFallbackWarning(t *testing.T) {
	// The common deployment: no purpose keys anywhere, so the runtime
	// purpose lookup falls back to the registry's "default" alias.
	noPurposeModels := func(firstContextLength int) []ModelConfig {
		return []ModelConfig{
			{Name: "first-model", Purpose: models.ModelPurposeChat, ContextLength: firstContextLength},
			{Name: "second-model", Purpose: models.ModelPurposeChat, ContextLength: 1000000},
		}
	}

	t.Run("fallback to the first configured model warns on its window", func(t *testing.T) {
		obs := captureConfigLogs(t)
		cfg := dreamingTestConfig(true)
		cfg.Models = noPurposeModels(100000)

		require.NoError(t, cfg.validateDreaming())

		assert.Equal(t, "first-model", dreamingWarnField(t, obs, dreamingContextLengthMsg, "model"),
			"the warning must check the backend the purpose lookup would actually use")
	})

	t.Run("explicit default-named model wins over the first model", func(t *testing.T) {
		obs := captureConfigLogs(t)
		cfg := dreamingTestConfig(true)
		cfg.Models = []ModelConfig{
			{Name: "first-model", Purpose: models.ModelPurposeChat, ContextLength: 1000000},
			{Name: "default", Purpose: models.ModelPurposeChat, ContextLength: 100000},
		}

		require.NoError(t, cfg.validateDreaming())

		assert.Equal(t, "default", dreamingWarnField(t, obs, dreamingContextLengthMsg, "model"))
	})

	t.Run("fallback within window does not warn", func(t *testing.T) {
		obs := captureConfigLogs(t)
		cfg := dreamingTestConfig(true)
		cfg.Models = noPurposeModels(1000000)

		require.NoError(t, cfg.validateDreaming())

		assert.False(t, dreamingSawWarn(t, obs, dreamingContextLengthMsg))
	})

	t.Run("purpose-tagged model is checked instead of the fallback", func(t *testing.T) {
		obs := captureConfigLogs(t)
		cfg := dreamingTestConfig(true)
		cfg.Models = []ModelConfig{
			{Name: "first-model", Purpose: models.ModelPurposeChat, ContextLength: 1000000},
			{Name: "sum", Purpose: models.ModelPurposeSummarization, ContextLength: 100000},
		}

		require.NoError(t, cfg.validateDreaming())

		assert.Equal(t, "sum", dreamingWarnField(t, obs, dreamingContextLengthMsg, "model"))
	})
}

// TestDreamingConfigValidateHookup pins the load-time entry point: a
// malformed dreaming job must fail the whole validate() pass, not just the
// section-local check.
func TestDreamingConfigValidateHookup(t *testing.T) {
	cfg := minimalValidConfig()
	require.NoError(t, cfg.validate())

	cfg.Dreaming.Jobs = []DreamingJobConfig{{ChatID: "chat_123", Schedule: "TZ=UTC 0 3 * * *"}}
	err := cfg.validate()
	require.Error(t, err)
	assert.Contains(t, err.Error(), "is not a canonical decimal int64")
}
