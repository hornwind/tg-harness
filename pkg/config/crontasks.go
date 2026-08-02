package config

import (
	"fmt"
	"time"
)

// CronTasksConfig holds configuration for the cron-task scheduling system.
// The system enables users to define scheduled jobs that send AI-generated
// prompts to specified Telegram chats at defined intervals.
type CronTasksConfig struct {
	// Enabled determines whether the cron-task system is active.
	// When false, no scheduled jobs will be executed.
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`

	// Timezone is the IANA timezone identifier for cron schedule evaluation.
	// Examples: "UTC", "America/New_York", "Europe/London"
	// Default: "UTC"
	Timezone string `yaml:"timezone" mapstructure:"timezone" validate:"omitempty,timezone"`

	// ControllerInterval is the interval at which the cron controller checks
	// for pending tasks. Format: "30s", "1m", etc.
	// Default: "30s"
	ControllerInterval string `yaml:"controller_interval" mapstructure:"controller_interval" validate:"omitempty,duration"`

	// ArchiveInterval is the interval for archiving completed task logs.
	// Format: "5m", "1h", etc.
	// Default: "5m"
	ArchiveInterval string `yaml:"archive_interval" mapstructure:"archive_interval" validate:"omitempty,duration"`

	// ArchiveAfter is the age threshold for archiving task logs.
	// Logs older than this duration will be moved to archive.
	// Format: "1h", "24h", "7d" (parsed as duration), etc.
	// Default: "1h"
	ArchiveAfter string `yaml:"archive_after" mapstructure:"archive_after" validate:"omitempty,duration"`

	// ArchiveDir is the directory path for archived task logs.
	// Required when Enabled is true.
	ArchiveDir string `yaml:"archive_dir" mapstructure:"archive_dir"`

	// Jobs is the list of scheduled cron job configurations.
	Jobs []CronJobConfig `yaml:"jobs" mapstructure:"jobs" validate:"dive"`
}

// CronJobConfig holds configuration for a single scheduled cron job.
type CronJobConfig struct {
	// Name is a unique identifier for the cron job.
	// Must be unique across all jobs in the configuration.
	Name string `yaml:"name" mapstructure:"name" validate:"required,min=1,max=100"`

	// Schedule is the cron expression defining when the job runs.
	// Format: standard 5-field cron (minute hour day month weekday)
	// Example: "0 9 * * *" (every day at 9:00 AM)
	Schedule string `yaml:"schedule" mapstructure:"schedule" validate:"required,cronexpr"`

	// ChatID is the Telegram chat ID where the prompt will be sent.
	// Must be a non-zero value.
	ChatID int64 `yaml:"chat_id" mapstructure:"chat_id" validate:"required,ne=0"`

	// Prompt is the text prompt to send to the AI for processing.
	// The AI response will be sent to the specified ChatID.
	Prompt string `yaml:"prompt" mapstructure:"prompt" validate:"required,min=1"`

	// Timeout is the maximum duration for job execution.
	// Format: "5m", "30s", etc.
	// Optional - defaults to system default if not specified.
	Timeout string `yaml:"timeout" mapstructure:"timeout" validate:"omitempty,duration"`

	// Enabled determines whether this job is active.
	// When false, the job will not be scheduled.
	// Default: true
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`

	// RunAsSubagent indicates whether to run the task with tool access.
	// When true, the task runs as a subagent with access to tools.
	// When false (default), the prompt is sent directly to the LLM.
	RunAsSubagent bool `yaml:"run_as_subagent" mapstructure:"run_as_subagent"`
	// Agent specifies the agent name to use as system prompt for cron runs.
	Agent string `yaml:"agent" mapstructure:"agent"`
	// ForkContext indicates whether to include full conversation history.
	ForkContext bool `yaml:"fork_context" mapstructure:"fork_context"`
	// Silent suppresses visible output in the Telegram chat when true.
	Silent bool `yaml:"silent" mapstructure:"silent"`
}

// JobConfig defines the configuration for a single scheduled cron job.
type JobConfig struct {
	// Enabled determines whether this job is active.
	Enabled bool
	// RunAsSubagent indicates whether to run the task as a subagent.
	RunAsSubagent bool
	// Agent specifies the agent name to use as system prompt for this run.
	Agent string
	// ForkContext indicates whether this run should include full conversation context.
	ForkContext bool
	// Silent suppresses visible output when true.
	Silent bool
	// ChatID is the Telegram chat ID where the prompt will be sent.
	ChatID int64
	// Timeout is the maximum duration for job execution.
	Timeout time.Duration
	// Name is a unique identifier for the cron job.
	Name string
	// Schedule is the cron expression defining when the job runs.
	Schedule string
	// Prompt is the text prompt to send to the AI for processing.
	Prompt string
}

// DefaultCronTasksConfig returns the default cron-tasks configuration.
func DefaultCronTasksConfig() CronTasksConfig {
	return CronTasksConfig{
		Enabled:            false,
		Timezone:           "UTC",
		ControllerInterval: "30s",
		ArchiveInterval:    "5m",
		ArchiveAfter:       "1h",
		ArchiveDir:         "./archive/cron",
		Jobs:               []CronJobConfig{},
	}
}

// GetControllerInterval returns the parsed controller interval duration.
func (c *CronTasksConfig) GetControllerInterval() (time.Duration, error) {
	if c.ControllerInterval == "" {
		return 30 * time.Second, nil
	}
	return time.ParseDuration(c.ControllerInterval)
}

// GetArchiveInterval returns the parsed archive interval duration.
func (c *CronTasksConfig) GetArchiveInterval() (time.Duration, error) {
	if c.ArchiveInterval == "" {
		return 5 * time.Minute, nil
	}
	return time.ParseDuration(c.ArchiveInterval)
}

// GetArchiveAfter returns the parsed archive-after duration.
func (c *CronTasksConfig) GetArchiveAfter() (time.Duration, error) {
	if c.ArchiveAfter == "" {
		return 1 * time.Hour, nil
	}
	return time.ParseDuration(c.ArchiveAfter)
}

// GetLocation returns the parsed timezone location.
func (c *CronTasksConfig) GetLocation() (*time.Location, error) {
	if c.Timezone == "" {
		return time.UTC, nil
	}
	return time.LoadLocation(c.Timezone)
}

// GetJobs returns the list of cron job configurations in the config-local JobConfig format.
// Satisfies cron.SchedulerConfig structurally.
func (c *CronTasksConfig) GetJobs() []JobConfig {
	jobs := make([]JobConfig, len(c.Jobs))
	for i, job := range c.Jobs {
		jobs[i] = JobConfig{
			Enabled:       job.Enabled,
			RunAsSubagent: job.RunAsSubagent,
			Agent:         job.Agent,
			ForkContext:   job.ForkContext,
			Silent:        job.Silent,
			ChatID:        job.ChatID,
			Timeout:       job.GetTimeoutOrDefault(),
			Name:          job.Name,
			Schedule:      job.Schedule,
			Prompt:        job.Prompt,
		}
	}
	return jobs
}

// GetTimeoutOrDefault returns the parsed timeout duration or a default value.
func (j *CronJobConfig) GetTimeoutOrDefault() time.Duration {
	if j.Timeout == "" {
		return 5 * time.Minute
	}
	d, err := time.ParseDuration(j.Timeout)
	if err != nil {
		return 5 * time.Minute
	}
	return d
}

// GetTimeout returns the parsed timeout duration for the job.
func (j *CronJobConfig) GetTimeout() (time.Duration, error) {
	if j.Timeout == "" {
		return 5 * time.Minute, nil
	}
	return time.ParseDuration(j.Timeout)
}

// Validate performs comprehensive validation of the CronTasksConfig.
// It combines struct tag validation with cross-field business rules.
func (c *CronTasksConfig) Validate() error {
	// 1. Struct tag validation
	if err := getCronValidator().Struct(c); err != nil {
		return fmt.Errorf("validation failed: %w", err)
	}

	// 2. Cross-field validation: archive_dir required when enabled
	if c.Enabled && c.ArchiveDir == "" {
		return fmt.Errorf("archive_dir must not be empty when cron is enabled")
	}

	// 3. Check for duplicate job names
	seen := make(map[string]bool)
	for _, job := range c.Jobs {
		if seen[job.Name] {
			return fmt.Errorf("duplicate job name: %q", job.Name)
		}
		seen[job.Name] = true
	}

	return nil
}

// GetCronTasksConfig returns the CronTasks configuration from the main config.
func (c *Config) GetCronTasksConfig() *CronTasksConfig {
	return &c.CronTasks
}
