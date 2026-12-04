package config

import (
	"fmt"
	"slices"
	"strconv"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	// dreamingDefaultWordBudget is the provisional nightly word budget for
	// the consolidator input window. Provisional until the operator gate
	// verifies the effective window on real deployments.
	dreamingDefaultWordBudget = 100000

	// dreamingDefaultRunTimeout is the cooperative deadline for one dreaming
	// run when run_timeout is unset. It requests cancellation across all
	// phases; it does not guarantee elapsed completion. The string form in
	// DefaultDreamingConfig ("2h") must stay equivalent.
	dreamingDefaultRunTimeout = 2 * time.Hour

	// dreamingDefaultGraphAgentMaxIterations bounds the graph agent's outer
	// tool-loop iterations per task.
	dreamingDefaultGraphAgentMaxIterations = 64

	// dreamingDefaultBufferDir is the root directory for per-chat dreaming
	// buffers when buffer_dir is unset.
	dreamingDefaultBufferDir = "./dreaming_buffer"

	// dreamingTokensPerWord converts the word budget into the conservative
	// token estimate used by the ContextLength config-load warning. Common
	// tokenizers emit roughly 1.3 tokens per English word; 2 deliberately
	// overestimates so the advisory warning errs toward firing rather than
	// staying silent. It bounds nothing at runtime.
	dreamingTokensPerWord = 2
)

// DreamingJobConfig is one per-chat dreaming job. Presence of a job in the
// list is what enables dreaming for that chat; there is no separate switch.
type DreamingJobConfig struct {
	// ChatID is the canonical decimal Telegram chat ID: the exact int64
	// decimal string with no prefix, leading zeros, plus sign, or
	// whitespace (the BoltDB chat-bucket naming rule for identity strings).
	ChatID string `yaml:"chat_id" mapstructure:"chat_id"`

	// Schedule is a 5-field cron expression that must carry its own explicit
	// TZ= or CRON_TZ= timezone prefix; no global dreaming schedule exists to
	// inherit one from.
	Schedule string `yaml:"schedule" mapstructure:"schedule"`
}

// DreamingConfig is the optional dreaming section. With an empty jobs list
// dreaming is fully disabled: nothing registers, captures, or runs.
type DreamingConfig struct {
	// Model names the backend for the dreaming graph agent, following the
	// graph_memory.llm_backends reference rules: a models[].name entry, the
	// implicit "default" alias, or empty for the chat default backend.
	Model string `yaml:"model" mapstructure:"model"`

	// WordBudget bounds the nightly consolidator input window in
	// whitespace-separated words. Zero or omitted selects the default.
	WordBudget int `yaml:"word_budget" mapstructure:"word_budget"`

	// RunTimeout is the cooperative run deadline as a duration string
	// ("2h", "90m"). Empty selects the default; unparsable or non-positive
	// values are rejected at load.
	RunTimeout string `yaml:"run_timeout" mapstructure:"run_timeout"`

	// GraphAgentMaxIterations is the outer iteration cap for the graph
	// agent. Zero or omitted selects the default.
	GraphAgentMaxIterations int `yaml:"graph_agent_max_iterations" mapstructure:"graph_agent_max_iterations"`

	// BufferDir is the root directory holding one buffer folder per chat.
	// Empty selects the default.
	BufferDir string `yaml:"buffer_dir" mapstructure:"buffer_dir"`

	// Jobs is the per-chat dreaming job list.
	Jobs []DreamingJobConfig `yaml:"jobs" mapstructure:"jobs"`
}

// DefaultDreamingConfig returns the disabled-by-default section: no jobs,
// default chat backend, provisional word budget, 2h run timeout, graph
// iteration cap 64, and the default buffer root.
func DefaultDreamingConfig() DreamingConfig {
	return DreamingConfig{
		Model:                   "",
		WordBudget:              dreamingDefaultWordBudget,
		RunTimeout:              "2h",
		GraphAgentMaxIterations: dreamingDefaultGraphAgentMaxIterations,
		BufferDir:               dreamingDefaultBufferDir,
		Jobs:                    []DreamingJobConfig{},
	}
}

// GetDreamingConfig returns the dreaming section of the main config. Read it
// at use time, never at package initialization.
func (c *Config) GetDreamingConfig() *DreamingConfig {
	return &c.Dreaming
}

// GetRunTimeout returns the parsed dreaming run timeout. An empty string
// selects the 2h default. A parse failure returns the error for the caller
// to handle; load-time validation already rejected unparsable values.
func (d *DreamingConfig) GetRunTimeout() (time.Duration, error) {
	if d.RunTimeout == "" {
		return dreamingDefaultRunTimeout, nil
	}
	parsed, err := time.ParseDuration(d.RunTimeout)
	if err != nil {
		return 0, fmt.Errorf("invalid dreaming run_timeout %q: %w", d.RunTimeout, err)
	}
	return parsed, nil
}

// effectiveWordBudget returns the configured budget, or the default when
// unset (negative values are rejected at load).
func (d *DreamingConfig) effectiveWordBudget() int {
	if d.WordBudget <= 0 {
		return dreamingDefaultWordBudget
	}
	return d.WordBudget
}

// DreamingJobName returns the deterministic cron job discriminator for a
// canonical chat ID: exactly "dreaming:" followed by the canonical decimal
// chat ID. The same job configuration always yields the same string; cron
// dispatch recognizes runs by this prefix.
func DreamingJobName(chatID string) string {
	return fmt.Sprintf("dreaming:%s", chatID)
}

// validateDreaming enforces the dreaming section semantics and emits the
// three non-fatal config-load warnings. Own value types and job
// well-formedness are checked whenever the section carries values, so a
// half-parsed section fails the load instead of surfacing later; the
// cron-enabled cross-check and the advisory warnings apply only when
// dreaming is enabled (jobs configured AND cron_tasks.enabled).
func (c *Config) validateDreaming() error {
	d := &c.Dreaming

	if d.RunTimeout != "" {
		parsed, err := time.ParseDuration(d.RunTimeout)
		if err != nil {
			return fmt.Errorf("dreaming.run_timeout %q is not a valid duration; use a duration string like \"2h\" or \"90m\"", d.RunTimeout)
		}
		if parsed <= 0 {
			return fmt.Errorf("dreaming.run_timeout must be a positive duration, got %q; use a duration string like \"2h\"", d.RunTimeout)
		}
	}
	if d.WordBudget < 0 {
		return fmt.Errorf("dreaming.word_budget must not be negative, got %d", d.WordBudget)
	}
	if d.GraphAgentMaxIterations < 0 {
		return fmt.Errorf("dreaming.graph_agent_max_iterations must not be negative, got %d", d.GraphAgentMaxIterations)
	}

	// A nonempty model reference must resolve now; an empty value means the
	// chat default backend and requires no cross-reference.
	if d.Model != "" {
		modelNames := make([]string, len(c.Models))
		for i := range c.Models {
			modelNames[i] = c.Models[i].Name
		}
		switch {
		case d.Model == "default":
			if len(c.Models) == 0 {
				return fmt.Errorf("dreaming.model cannot use the \"default\" alias because no models are configured; configure at least one model or name an explicit backend")
			}
		case !slices.Contains(modelNames, d.Model):
			return fmt.Errorf("dreaming.model %q does not name a configured model; set it to a models[].name entry, the implicit \"default\" alias, or leave it empty for the chat default backend", d.Model)
		}
	}

	seenChats := make(map[string]struct{}, len(d.Jobs))
	for i, job := range d.Jobs {
		if job.ChatID == "" {
			return fmt.Errorf("dreaming.jobs[%d].chat_id is required; set it to the exact decimal Telegram chat ID, e.g. 123456789", i)
		}
		chatID, err := strconv.ParseInt(job.ChatID, 10, 64)
		if err != nil || strconv.FormatInt(chatID, 10) != job.ChatID {
			return fmt.Errorf("dreaming.jobs[%d].chat_id %q is not a canonical decimal int64; write the exact Telegram chat ID with no prefix, leading zeros, plus sign, or whitespace", i, job.ChatID)
		}
		if chatID == 0 {
			return fmt.Errorf("dreaming.jobs[%d].chat_id must be a nonzero Telegram chat ID, got 0", i)
		}
		if _, dup := seenChats[job.ChatID]; dup {
			return fmt.Errorf("dreaming.jobs[%d].chat_id %q duplicates an earlier dreaming job; at most one dreaming job per chat", i, job.ChatID)
		}
		seenChats[job.ChatID] = struct{}{}
		if job.Schedule == "" {
			return fmt.Errorf("dreaming.jobs[%d].schedule is required; set a 5-field cron expression with an explicit TZ= or CRON_TZ= timezone, e.g. \"TZ=UTC 0 3 * * *\"", i)
		}
		if err := validateDreamingSchedule(job.Schedule); err != nil {
			return fmt.Errorf("dreaming.jobs[%d].%w", i, err)
		}
	}

	c.warnDreaming(d)
	return nil
}

// warnDreaming emits the three non-fatal dreaming config-load warnings:
// jobs configured while cron is disabled; an empty context_compaction_prompt
// while dreaming is enabled; and the word budget's conservative token
// estimate exceeding a summarization backend's declared context_length.
// None of them rejects the load or bounds anything at runtime.
func (c *Config) warnDreaming(d *DreamingConfig) {
	logger := logging.GetLogger().WithString("component", "config")

	if len(d.Jobs) > 0 && !c.CronTasks.Enabled {
		logger.WithInt("jobs", len(d.Jobs)).
			Warn("dreaming jobs are configured but cron_tasks.enabled is false; dreaming registration is skipped and dreaming stays disabled")
	}

	// Dreaming is enabled only when jobs exist AND cron is enabled; with
	// cron disabled the warning above already fired and the remaining
	// checks would be noise.
	if len(d.Jobs) == 0 || !c.CronTasks.Enabled {
		return
	}

	if c.ContextCompactionPrompt == "" {
		logger.WithInt("jobs", len(d.Jobs)).
			Warn("context_compaction_prompt is empty while dreaming is enabled; the dreaming tail summary will use the documented fallback prompt")
	}

	budget := d.effectiveWordBudget()
	estimate := int64(budget) * dreamingTokensPerWord
	for _, m := range effectiveSummarizationModels(c.Models) {
		if m.ContextLength <= 0 {
			continue
		}
		if estimate > int64(m.ContextLength) {
			logger.WithString("model", m.Name).
				WithInt64("word_budget", int64(budget)).
				WithInt64("estimated_tokens", estimate).
				WithInt64("context_length", int64(m.ContextLength)).
				Warn("dreaming word budget's conservative token estimate exceeds the summarization backend's declared context_length; the estimate is advisory only and bounds nothing")
		}
	}
}

// effectiveSummarizationModels returns the models whose declared
// ContextLength the budget warning checks: the summarization-purpose models
// when any exist, else the single model the runtime purpose lookup falls
// back to. That fallback is the backend registry's "default" alias, which a
// model literally named "default" supplies, or otherwise the first
// configured model - so a deployment with no purpose keys still gets the
// advisory warning against the backend dreaming would actually use. With no
// models at all there is nothing to check.
func effectiveSummarizationModels(ms []ModelConfig) []ModelConfig {
	var summarized []ModelConfig
	for i := range ms {
		if ms[i].Purpose == models.ModelPurposeSummarization {
			summarized = append(summarized, ms[i])
		}
	}
	if len(summarized) > 0 {
		return summarized
	}
	for i := range ms {
		if ms[i].Name == "default" {
			return []ModelConfig{ms[i]}
		}
	}
	if len(ms) > 0 {
		return []ModelConfig{ms[0]}
	}
	return nil
}
