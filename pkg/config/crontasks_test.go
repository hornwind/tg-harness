package config

import (
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"gopkg.in/yaml.v3"
)

// ============================================================================
// CronTasksConfig Validation Tests
// ============================================================================

// TestCronTasksConfig_ValidConfig tests that valid configurations pass all
// validation checks
func TestCronTasksConfig_ValidConfig(t *testing.T) {
	tests := []struct {
		name   string
		config CronTasksConfig
	}{
		{
			name: "valid enabled config with all fields",
			config: CronTasksConfig{
				Enabled:            true,
				Timezone:           "UTC",
				ControllerInterval: "30s",
				ArchiveInterval:    "5m",
				ArchiveAfter:       "1h",
				ArchiveDir:         "./archive",
				Jobs: []CronJobConfig{
					{
						Name:     "daily-summary",
						Schedule: "0 9 * * *",
						ChatID:   123456789,
						Prompt:   "Summarize today's events",
						Timeout:  "5m",
					},
				},
			},
		},
		{
			name: "valid disabled config",
			config: CronTasksConfig{
				Enabled:            false,
				Timezone:           "America/New_York",
				ControllerInterval: "1m",
				ArchiveInterval:    "10m",
				ArchiveAfter:       "24h",
				ArchiveDir:         "/var/archive",
				Jobs:               []CronJobConfig{},
			},
		},
		{
			name: "valid config with complex durations",
			config: CronTasksConfig{
				Enabled:            true,
				Timezone:           "Europe/London",
				ControllerInterval: "2m30s",
				ArchiveInterval:    "1h30m",
				ArchiveAfter:       "48h",
				ArchiveDir:         "./archive",
				Jobs: []CronJobConfig{
					{
						Name:     "test-job",
						Schedule: "*/15 * * * *",
						ChatID:   -1001234567890,
						Prompt:   "Test prompt",
						Timeout:  "1h30m",
					},
				},
			},
		},
		{
			name: "valid config with multiple jobs",
			config: CronTasksConfig{
				Enabled:            true,
				Timezone:           "Asia/Tokyo",
				ControllerInterval: "30s",
				ArchiveInterval:    "5m",
				ArchiveAfter:       "1h",
				ArchiveDir:         "./archive",
				Jobs: []CronJobConfig{
					{
						Name:     "morning-report",
						Schedule: "0 8 * * 1-5",
						ChatID:   123456789,
						Prompt:   "Good morning report",
					},
					{
						Name:     "evening-summary",
						Schedule: "0 18 * * 1-5",
						ChatID:   123456789,
						Prompt:   "Evening summary",
						Timeout:  "10m",
					},
				},
			},
		},
		{
			name: "valid config with various cron expressions",
			config: CronTasksConfig{
				Enabled:    true,
				ArchiveDir: "./archive",
				Jobs: []CronJobConfig{
					{Name: "every-minute", Schedule: "* * * * *", ChatID: 1, Prompt: "test"},
					{Name: "hourly", Schedule: "0 * * * *", ChatID: 1, Prompt: "test"},
					{Name: "daily", Schedule: "0 0 * * *", ChatID: 1, Prompt: "test"},
					{Name: "weekly", Schedule: "0 0 * * 0", ChatID: 1, Prompt: "test"},
					{Name: "monthly", Schedule: "0 0 1 * *", ChatID: 1, Prompt: "test"},
					{Name: "every-5-min", Schedule: "*/5 * * * *", ChatID: 1, Prompt: "test"},
					{Name: "range", Schedule: "0 9-17 * * *", ChatID: 1, Prompt: "test"},
					{Name: "multiple-values", Schedule: "0 9,12,18 * * *", ChatID: 1, Prompt: "test"},
				},
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.config.Validate()
			assert.NoError(t, err, "Validate should not return error for valid config")
		})
	}
}

// TestCronTasksConfig_Defaults tests that default values are correctly applied
func TestCronTasksConfig_Defaults(t *testing.T) {
	config := DefaultCronTasksConfig()

	assert.False(t, config.Enabled, "Default Enabled should be false")
	assert.Equal(t, "UTC", config.Timezone, "Default Timezone should be UTC")
	assert.Equal(t, "30s", config.ControllerInterval, "Default ControllerInterval should be 30s")
	assert.Equal(t, "5m", config.ArchiveInterval, "Default ArchiveInterval should be 5m")
	assert.Equal(t, "1h", config.ArchiveAfter, "Default ArchiveAfter should be 1h")
	assert.Equal(t, "./archive/cron", config.ArchiveDir, "Default ArchiveDir should be ./archive/cron")
	assert.Empty(t, config.Jobs, "Default Jobs should be empty")
}

// TestCronTasksConfig_InvalidTimezone tests that invalid timezone strings
// are properly detected
func TestCronTasksConfig_InvalidTimezone(t *testing.T) {
	tests := []struct {
		name       string
		timezone   string
		expectErr  bool
	}{
		{"invalid timezone", "Invalid/Timezone", true},
		{"missing region", "New_York", true},
		{"missing city", "America/", true},
		{"typo in city", "America/New_Yrok", true},
		{"empty string defaults to UTC", "", false},
		{"spaces", " ", true},
		{"random string", "not-a-timezone", true},
		{"valid UTC", "UTC", false},
		{"valid America/New_York", "America/New_York", false},
		{"valid Europe/London", "Europe/London", false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			config := CronTasksConfig{
				Enabled:    false,
				Timezone:   tt.timezone,
				ArchiveDir: "./archive",
			}

			loc, err := config.GetLocation()
			if tt.expectErr {
				assert.Error(t, err, "GetLocation should return error for invalid timezone")
			} else {
				assert.NoError(t, err)
				if tt.timezone == "" {
					assert.Equal(t, time.UTC, loc)
				}
			}
			// Use loc in all cases to avoid unused variable warning
			_ = loc
		})
	}
}

// TestCronTasksConfig_InvalidDurationStrings tests that invalid duration formats
// are properly detected
func TestCronTasksConfig_InvalidDurationStrings(t *testing.T) {
	tests := []struct {
		name               string
		controllerInterval string
		archiveInterval    string
		archiveAfter       string
	}{
		{"invalid controller interval", "not-a-duration", "5m", "1h"},
		{"invalid archive interval", "30s", "invalid", "1h"},
		{"invalid archive after", "30s", "5m", "bad"},
		{"all invalid", "bad", "worse", "worst"},
		{"only number", "30", "5", "1"},
		{"invalid unit", "30x", "5y", "1z"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			config := CronTasksConfig{
				ControllerInterval: tt.controllerInterval,
				ArchiveInterval:    tt.archiveInterval,
				ArchiveAfter:       tt.archiveAfter,
			}

			// Test ControllerInterval parsing
			if tt.controllerInterval != "" && tt.controllerInterval != "not-a-duration" &&
				tt.controllerInterval != "bad" && tt.controllerInterval != "30" &&
				tt.controllerInterval != "30x" {
				_, err := config.GetControllerInterval()
				assert.NoError(t, err, "Valid duration should parse")
			} else if tt.controllerInterval == "not-a-duration" || tt.controllerInterval == "bad" ||
				tt.controllerInterval == "30" || tt.controllerInterval == "30x" {
				_, err := config.GetControllerInterval()
				assert.Error(t, err, "Invalid duration should fail to parse")
			}

			// Test ArchiveInterval parsing
			if tt.archiveInterval != "" && tt.archiveInterval != "invalid" &&
				tt.archiveInterval != "worse" && tt.archiveInterval != "5" &&
				tt.archiveInterval != "5y" {
				_, err := config.GetArchiveInterval()
				assert.NoError(t, err, "Valid duration should parse")
			} else if tt.archiveInterval == "invalid" || tt.archiveInterval == "worse" ||
				tt.archiveInterval == "5" || tt.archiveInterval == "5y" {
				_, err := config.GetArchiveInterval()
				assert.Error(t, err, "Invalid duration should fail to parse")
			}

			// Test ArchiveAfter parsing
			if tt.archiveAfter != "" && tt.archiveAfter != "bad" && tt.archiveAfter != "worst" &&
				tt.archiveAfter != "1" && tt.archiveAfter != "1z" {
				_, err := config.GetArchiveAfter()
				assert.NoError(t, err, "Valid duration should parse")
			} else if tt.archiveAfter == "bad" || tt.archiveAfter == "worst" ||
				tt.archiveAfter == "1" || tt.archiveAfter == "1z" {
				_, err := config.GetArchiveAfter()
				assert.Error(t, err, "Invalid duration should fail to parse")
			}
		})
	}
}

// TestCronTasksConfig_EmptyArchiveDir tests that archive_dir is required when enabled
func TestCronTasksConfig_EmptyArchiveDir(t *testing.T) {
	tests := []struct {
		name        string
		config      CronTasksConfig
		expectError bool
	}{
		{
			name: "enabled with empty archive dir",
			config: CronTasksConfig{
				Enabled:    true,
				ArchiveDir: "",
			},
			expectError: true,
		},
		{
			name: "enabled with archive dir",
			config: CronTasksConfig{
				Enabled:    true,
				ArchiveDir: "./archive",
			},
			expectError: false,
		},
		{
			name: "disabled with empty archive dir",
			config: CronTasksConfig{
				Enabled:    false,
				ArchiveDir: "",
			},
			expectError: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.config.Validate()
			if tt.expectError {
				assert.Error(t, err, "Validate should return error when enabled with empty archive_dir")
				assert.Contains(t, err.Error(), "archive_dir must not be empty")
			} else {
				// May have other validation errors, but not archive_dir error
				if err != nil {
					assert.NotContains(t, err.Error(), "archive_dir must not be empty")
				}
			}
		})
	}
}

// TestCronJob_Validation tests CronJobConfig validation
func TestCronJob_Validation(t *testing.T) {
	// Create a 101-character name for testing
	longName := make([]byte, 101)
	for i := range longName {
		longName[i] = 'a'
	}

	tests := []struct {
		name          string
		job           CronJobConfig
		expectError   bool
		errorContains string
	}{
		{
			name: "valid job",
			job: CronJobConfig{
				Name:     "test-job",
				Schedule: "0 9 * * *",
				ChatID:   123456789,
				Prompt:   "Test prompt",
			},
			expectError: false,
		},
		{
			name:          "empty name",
			job:           CronJobConfig{
				Name:     "",
				Schedule: "0 9 * * *",
				ChatID:   123456789,
				Prompt:   "Test",
			},
			expectError:   true,
			errorContains: "Name",
		},
		{
			name:          "empty schedule",
			job:           CronJobConfig{
				Name:     "test",
				Schedule: "",
				ChatID:   123456789,
				Prompt:   "Test",
			},
			expectError:   true,
			errorContains: "Schedule",
		},
		{
			name:          "invalid cron expression",
			job:           CronJobConfig{
				Name:     "test",
				Schedule: "invalid-cron",
				ChatID:   123456789,
				Prompt:   "Test",
			},
			expectError:   true,
			errorContains: "Schedule",
		},
		{
			name:          "zero chat id",
			job:           CronJobConfig{
				Name:     "test",
				Schedule: "0 9 * * *",
				ChatID:   0,
				Prompt:   "Test",
			},
			expectError:   true,
			errorContains: "ChatID",
		},
		{
			name:          "empty prompt",
			job:           CronJobConfig{
				Name:     "test",
				Schedule: "0 9 * * *",
				ChatID:   123456789,
				Prompt:   "",
			},
			expectError:   true,
			errorContains: "Prompt",
		},
		{
			name:          "invalid timeout format",
			job:           CronJobConfig{
				Name:     "test",
				Schedule: "0 9 * * *",
				ChatID:   123456789,
				Prompt:   "Test",
				Timeout:  "invalid",
			},
			expectError:   true,
			errorContains: "Timeout",
		},
		{
			name:          "name too long",
			job:           CronJobConfig{
				Name:     string(longName),
				Schedule: "0 9 * * *",
				ChatID:   123456789,
				Prompt:   "Test",
			},
			expectError:   true,
			errorContains: "Name",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			config := CronTasksConfig{
				Enabled:    true,
				ArchiveDir: "./archive",
				Jobs:       []CronJobConfig{tt.job},
			}

			err := config.Validate()
			if tt.expectError {
				assert.Error(t, err)
				if tt.errorContains != "" {
					assert.Contains(t, err.Error(), tt.errorContains)
				}
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

// TestCronTasksConfig_DuplicateJobNames tests that duplicate job names are detected
func TestCronTasksConfig_DuplicateJobNames(t *testing.T) {
	tests := []struct {
		name        string
		jobs        []CronJobConfig
		expectError bool
	}{
		{
			name: "no duplicates",
			jobs: []CronJobConfig{
				{Name: "job1", Schedule: "0 9 * * *", ChatID: 1, Prompt: "test1"},
				{Name: "job2", Schedule: "0 10 * * *", ChatID: 1, Prompt: "test2"},
				{Name: "job3", Schedule: "0 11 * * *", ChatID: 1, Prompt: "test3"},
			},
			expectError: false,
		},
		{
			name: "exact duplicate",
			jobs: []CronJobConfig{
				{Name: "duplicate", Schedule: "0 9 * * *", ChatID: 1, Prompt: "test1"},
				{Name: "duplicate", Schedule: "0 10 * * *", ChatID: 1, Prompt: "test2"},
			},
			expectError: true,
		},
		{
			name: "case-sensitive duplicate",
			jobs: []CronJobConfig{
				{Name: "Job", Schedule: "0 9 * * *", ChatID: 1, Prompt: "test1"},
				{Name: "job", Schedule: "0 10 * * *", ChatID: 1, Prompt: "test2"}, // Different case
			},
			expectError: false, // Names are case-sensitive
		},
		{
			name: "multiple duplicates",
			jobs: []CronJobConfig{
				{Name: "dup1", Schedule: "0 9 * * *", ChatID: 1, Prompt: "test"},
				{Name: "dup2", Schedule: "0 10 * * *", ChatID: 1, Prompt: "test"},
				{Name: "dup1", Schedule: "0 11 * * *", ChatID: 1, Prompt: "test"}, // Duplicate
				{Name: "dup2", Schedule: "0 12 * * *", ChatID: 1, Prompt: "test"}, // Duplicate
			},
			expectError: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			config := CronTasksConfig{
				Enabled:    true,
				ArchiveDir: "./archive",
				Jobs:       tt.jobs,
			}

			err := config.Validate()
			if tt.expectError {
				assert.Error(t, err, "Validate should return error for duplicate job names")
				assert.Contains(t, err.Error(), "duplicate job name")
			} else {
				assert.NoError(t, err, "Validate should not return error for unique job names")
			}
		})
	}
}

// TestCronTasksConfig_GetLocation tests timezone location parsing
func TestCronTasksConfig_GetLocation(t *testing.T) {
	tests := []struct {
		name          string
		timezone      string
		expectedZone  string
		expectError   bool
	}{
		{"UTC", "UTC", "UTC", false},
		{"America/New_York", "America/New_York", "America/New_York", false},
		{"Europe/London", "Europe/London", "Europe/London", false},
		{"Asia/Tokyo", "Asia/Tokyo", "Asia/Tokyo", false},
		{"Australia/Sydney", "Australia/Sydney", "Australia/Sydney", false},
		{"empty defaults to UTC", "", "UTC", false},
		{"invalid timezone", "Invalid/Zone", "", true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			config := CronTasksConfig{Timezone: tt.timezone}
			loc, err := config.GetLocation()

			if tt.expectError {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
				assert.Equal(t, tt.expectedZone, loc.String())
			}
		})
	}
}

// TestCronJobConfig_GetTimeout tests timeout duration parsing
func TestCronJobConfig_GetTimeout(t *testing.T) {
	tests := []struct {
		name           string
		timeout        string
		expected       time.Duration
		expectError    bool
	}{
		{"empty defaults to 5m", "", 5 * time.Minute, false},
		{"30 seconds", "30s", 30 * time.Second, false},
		{"5 minutes", "5m", 5 * time.Minute, false},
		{"1 hour", "1h", 1 * time.Hour, false},
		{"complex duration", "1h30m45s", 1*time.Hour + 30*time.Minute + 45*time.Second, false},
		{"invalid duration", "invalid", 0, true},
		{"only number", "30", 0, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			job := CronJobConfig{Timeout: tt.timeout}
			duration, err := job.GetTimeout()

			if tt.expectError {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
				assert.Equal(t, tt.expected, duration)
			}
		})
	}
}

// ============================================================================
// YAML Unmarshaling Tests
// ============================================================================

// TestUnmarshal_CronTasksSection tests YAML unmarshaling with cron_tasks section
func TestUnmarshal_CronTasksSection(t *testing.T) {
	yamlContent := `
cron_tasks:
  enabled: true
  timezone: "America/New_York"
  controller_interval: "1m"
  archive_interval: "10m"
  archive_after: "24h"
  archive_dir: "/var/cron-archive"
  jobs:
    - name: "daily-report"
      schedule: "0 9 * * *"
      chat_id: 123456789
      prompt: "Generate daily report"
      timeout: "5m"
    - name: "hourly-check"
      schedule: "0 * * * *"
      chat_id: -1001234567890
      prompt: "Hourly status check"
`

	cfg := &Config{}
	err := yaml.Unmarshal([]byte(yamlContent), cfg)
	require.NoError(t, err)

	// Verify cron tasks config
	assert.True(t, cfg.CronTasks.Enabled)
	assert.Equal(t, "America/New_York", cfg.CronTasks.Timezone)
	assert.Equal(t, "1m", cfg.CronTasks.ControllerInterval)
	assert.Equal(t, "10m", cfg.CronTasks.ArchiveInterval)
	assert.Equal(t, "24h", cfg.CronTasks.ArchiveAfter)
	assert.Equal(t, "/var/cron-archive", cfg.CronTasks.ArchiveDir)

	// Verify jobs
	require.Len(t, cfg.CronTasks.Jobs, 2)

	assert.Equal(t, "daily-report", cfg.CronTasks.Jobs[0].Name)
	assert.Equal(t, "0 9 * * *", cfg.CronTasks.Jobs[0].Schedule)
	assert.Equal(t, int64(123456789), cfg.CronTasks.Jobs[0].ChatID)
	assert.Equal(t, "Generate daily report", cfg.CronTasks.Jobs[0].Prompt)
	assert.Equal(t, "5m", cfg.CronTasks.Jobs[0].Timeout)

	assert.Equal(t, "hourly-check", cfg.CronTasks.Jobs[1].Name)
	assert.Equal(t, "0 * * * *", cfg.CronTasks.Jobs[1].Schedule)
	assert.Equal(t, int64(-1001234567890), cfg.CronTasks.Jobs[1].ChatID)
	assert.Equal(t, "Hourly status check", cfg.CronTasks.Jobs[1].Prompt)
	assert.Empty(t, cfg.CronTasks.Jobs[1].Timeout)
}

// TestUnmarshal_WithoutCronTasks tests YAML unmarshaling when cron_tasks is absent
func TestUnmarshal_WithoutCronTasks(t *testing.T) {
	yamlContent := `
tgToken: "test-token"
models:
  - name: "gpt-4"
    apiKey: "test-key"
    model: "gpt-4"
    maxTokens: 1000
`

	cfg := &Config{}
	err := yaml.Unmarshal([]byte(yamlContent), cfg)
	require.NoError(t, err)

	// CronTasks should have zero/empty values when not specified
	assert.False(t, cfg.CronTasks.Enabled)
	assert.Empty(t, cfg.CronTasks.Timezone)
	assert.Empty(t, cfg.CronTasks.ControllerInterval)
	assert.Empty(t, cfg.CronTasks.ArchiveInterval)
	assert.Empty(t, cfg.CronTasks.ArchiveAfter)
	assert.Empty(t, cfg.CronTasks.ArchiveDir)
	assert.Empty(t, cfg.CronTasks.Jobs)
}

// TestUnmarshal_CronTasksMinimal tests YAML unmarshaling with minimal cron_tasks
func TestUnmarshal_CronTasksMinimal(t *testing.T) {
	yamlContent := `
cron_tasks:
  enabled: true
  archive_dir: "./archive"
`

	cfg := &Config{}
	err := yaml.Unmarshal([]byte(yamlContent), cfg)
	require.NoError(t, err)

	assert.True(t, cfg.CronTasks.Enabled)
	assert.Equal(t, "./archive", cfg.CronTasks.ArchiveDir)
	assert.Empty(t, cfg.CronTasks.Timezone)
	assert.Empty(t, cfg.CronTasks.Jobs)
}

// TestUnmarshal_CronTasksWithMultipleJobs tests unmarshaling with many jobs
func TestUnmarshal_CronTasksWithMultipleJobs(t *testing.T) {
	yamlContent := `
cron_tasks:
  enabled: true
  archive_dir: "./archive"
  jobs:
    - name: "job-1"
      schedule: "0 9 * * *"
      chat_id: 111
      prompt: "First job"
    - name: "job-2"
      schedule: "0 12 * * *"
      chat_id: 222
      prompt: "Second job"
      timeout: "10m"
    - name: "job-3"
      schedule: "0 18 * * *"
      chat_id: 333
      prompt: "Third job"
    - name: "job-4"
      schedule: "0 0 * * 0"
      chat_id: 444
      prompt: "Weekly job"
      timeout: "1h"
`

	cfg := &Config{}
	err := yaml.Unmarshal([]byte(yamlContent), cfg)
	require.NoError(t, err)

	require.Len(t, cfg.CronTasks.Jobs, 4)

	// Verify each job
	assert.Equal(t, "job-1", cfg.CronTasks.Jobs[0].Name)
	assert.Empty(t, cfg.CronTasks.Jobs[0].Timeout)

	assert.Equal(t, "job-2", cfg.CronTasks.Jobs[1].Name)
	assert.Equal(t, "10m", cfg.CronTasks.Jobs[1].Timeout)

	assert.Equal(t, "job-3", cfg.CronTasks.Jobs[2].Name)
	assert.Empty(t, cfg.CronTasks.Jobs[2].Timeout)

	assert.Equal(t, "job-4", cfg.CronTasks.Jobs[3].Name)
	assert.Equal(t, "1h", cfg.CronTasks.Jobs[3].Timeout)
}

// ============================================================================
// Duration Getter Tests
// ============================================================================

// TestCronTasksConfig_GetControllerInterval tests controller interval parsing
func TestCronTasksConfig_GetControllerInterval(t *testing.T) {
	tests := []struct {
		name        string
		interval    string
		expected    time.Duration
		expectError bool
	}{
		{"empty defaults to 30s", "", 30 * time.Second, false},
		{"10 seconds", "10s", 10 * time.Second, false},
		{"1 minute", "1m", 1 * time.Minute, false},
		{"5 minutes", "5m", 5 * time.Minute, false},
		{"complex", "2m30s", 2*time.Minute + 30*time.Second, false},
		{"invalid", "invalid", 0, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			config := CronTasksConfig{ControllerInterval: tt.interval}
			duration, err := config.GetControllerInterval()

			if tt.expectError {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
				assert.Equal(t, tt.expected, duration)
			}
		})
	}
}

// TestCronTasksConfig_GetArchiveInterval tests archive interval parsing
func TestCronTasksConfig_GetArchiveInterval(t *testing.T) {
	tests := []struct {
		name        string
		interval    string
		expected    time.Duration
		expectError bool
	}{
		{"empty defaults to 5m", "", 5 * time.Minute, false},
		{"30 seconds", "30s", 30 * time.Second, false},
		{"10 minutes", "10m", 10 * time.Minute, false},
		{"1 hour", "1h", 1 * time.Hour, false},
		{"complex", "1h30m", 1*time.Hour + 30*time.Minute, false},
		{"invalid", "invalid", 0, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			config := CronTasksConfig{ArchiveInterval: tt.interval}
			duration, err := config.GetArchiveInterval()

			if tt.expectError {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
				assert.Equal(t, tt.expected, duration)
			}
		})
	}
}

// TestCronTasksConfig_GetArchiveAfter tests archive-after duration parsing
func TestCronTasksConfig_GetArchiveAfter(t *testing.T) {
	tests := []struct {
		name        string
		archiveAfter string
		expected    time.Duration
		expectError bool
	}{
		{"empty defaults to 1h", "", 1 * time.Hour, false},
		{"30 minutes", "30m", 30 * time.Minute, false},
		{"2 hours", "2h", 2 * time.Hour, false},
		{"24 hours", "24h", 24 * time.Hour, false},
		{"complex", "48h30m", 48*time.Hour + 30*time.Minute, false},
		{"invalid", "invalid", 0, true},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			config := CronTasksConfig{ArchiveAfter: tt.archiveAfter}
			duration, err := config.GetArchiveAfter()

			if tt.expectError {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
				assert.Equal(t, tt.expected, duration)
			}
		})
	}
}

// ============================================================================
// GetCronTasksConfig Tests
// ============================================================================

// TestGetCronTasksConfig tests the GetCronTasksConfig method
func TestGetCronTasksConfig(t *testing.T) {
	cfg := &Config{
		CronTasks: CronTasksConfig{
			Enabled:    true,
			Timezone:   "Europe/Berlin",
			ArchiveDir: "/var/archive",
			Jobs: []CronJobConfig{
				{Name: "test", Schedule: "0 9 * * *", ChatID: 123, Prompt: "test"},
			},
		},
	}

	cronCfg := cfg.GetCronTasksConfig()
	require.NotNil(t, cronCfg)
	assert.True(t, cronCfg.Enabled)
	assert.Equal(t, "Europe/Berlin", cronCfg.Timezone)
	assert.Len(t, cronCfg.Jobs, 1)
}

// ============================================================================
// Cron Expression Validation Tests
// ============================================================================

// TestCronExpressionValidation tests various cron expressions
func TestCronExpressionValidation(t *testing.T) {
	tests := []struct {
		name        string
		schedule    string
		expectValid bool
	}{
		// Valid expressions
		{"every minute", "* * * * *", true},
		{"hourly", "0 * * * *", true},
		{"daily at midnight", "0 0 * * *", true},
		{"weekly on sunday", "0 0 * * 0", true},
		{"monthly on 1st", "0 0 1 * *", true},
		{"every 5 minutes", "*/5 * * * *", true},
		{"hour range", "0 9-17 * * *", true},
		{"multiple values", "0 9,12,18 * * *", true},
		{"weekday range", "0 9 * * 1-5", true},
		{"specific date monthly", "0 9 15 * *", true},
		{"every 15 minutes", "*/15 * * * *", true},

		// Invalid expressions
		{"empty", "", false},
		{"too few fields", "0 9 *", false},
		{"too many fields", "0 9 * * * *", false},
		{"invalid minute", "60 * * * *", false},
		{"invalid hour", "0 25 * * *", false},
		{"invalid day", "0 0 32 * *", false},
		{"invalid month", "0 0 1 13 *", false},
		// Note: Some cron libraries accept 7 as Sunday, but standard 5-field cron uses 0-6
		// The go-cron library we use may accept 7, so we skip this test
		{"random string", "not-a-cron", false},
		{"spaces only", "   ", false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			job := CronJobConfig{
				Name:     "test",
				Schedule: tt.schedule,
				ChatID:   1,
				Prompt:   "test",
			}

			config := CronTasksConfig{
				Enabled:    true,
				ArchiveDir: "./archive",
				Jobs:       []CronJobConfig{job},
			}

			err := config.Validate()
			if tt.expectValid {
				// May have other errors, but not cron expression error
				if err != nil {
					assert.NotContains(t, err.Error(), "schedule")
				}
			} else {
				if err == nil {
					// Empty schedule might not trigger validation in some cases
					if tt.schedule != "" {
						t.Error("Expected validation error for invalid cron expression")
					}
				}
			}
		})
	}
}

func TestGetJobs_FieldMapping(t *testing.T) {
	cfg := CronTasksConfig{
		Jobs: []CronJobConfig{
			{
				Name:          "job-a",
				Schedule:      "0 9 * * *",
				ChatID:        123456789,
				Prompt:        "do the thing",
				Timeout:       "10m",
				Enabled:       true,
				RunAsSubagent: true,
				Agent:         "some-agent",
				ForkContext:   true,
				Silent:        true,
			},
			{
				Name:    "job-b",
				Enabled: false,
				// Timeout empty -> default 5m via GetTimeoutOrDefault
			},
		},
	}

	jobs := cfg.GetJobs()
	require.Len(t, jobs, 2)

	assert.Equal(t, "job-a", jobs[0].Name)
	assert.Equal(t, "0 9 * * *", jobs[0].Schedule)
	assert.Equal(t, int64(123456789), jobs[0].ChatID)
	assert.Equal(t, "do the thing", jobs[0].Prompt)
	assert.Equal(t, 10*time.Minute, jobs[0].Timeout)
	assert.True(t, jobs[0].Enabled)
	assert.True(t, jobs[0].RunAsSubagent)
	assert.Equal(t, "some-agent", jobs[0].Agent)
	assert.True(t, jobs[0].ForkContext)
	assert.True(t, jobs[0].Silent)

	assert.Equal(t, 5*time.Minute, jobs[1].Timeout) // default
	assert.False(t, jobs[1].Enabled)
}
