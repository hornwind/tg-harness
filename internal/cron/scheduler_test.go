package cron

import (
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// mockRepository implements RunRepository for testing
type mockRepository struct {
	mu sync.RWMutex

	// Run storage
	runs map[string]*Run

	// Call tracking
	createRunCalls []string
	createRunError error
}

// newMockRepository creates a new mock repository
func newMockRepository() *mockRepository {
	return &mockRepository{
		runs: make(map[string]*Run),
	}
}

// CreateRun creates a new run (generates ID if empty)
func (m *mockRepository) CreateRun(run *Run) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.createRunError != nil {
		return m.createRunError
	}

	// Generate ID if empty (mimics real implementation)
	if run.ID == "" {
		run.ID = "test-run-" + time.Now().Format("20060102150405")
	}

	m.runs[run.ID] = run
	m.createRunCalls = append(m.createRunCalls, run.ID)
	return nil
}

// GetRun retrieves a run by ID
func (m *mockRepository) GetRun(runID string) (*Run, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	run, exists := m.runs[runID]
	if !exists {
		return nil, ErrRunNotFound
	}
	return run, nil
}

// UpdateRun updates an existing run
func (m *mockRepository) UpdateRun(run *Run) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if _, exists := m.runs[run.ID]; !exists {
		return ErrRunNotFound
	}
	m.runs[run.ID] = run
	return nil
}

// DeleteRun removes a run record
func (m *mockRepository) DeleteRun(runID string) error {
	m.mu.Lock()
	defer m.mu.Unlock()

	if _, exists := m.runs[runID]; !exists {
		return ErrRunNotFound
	}
	delete(m.runs, runID)
	return nil
}

// ListPendingRuns returns all runs with pending status older than the threshold
func (m *mockRepository) ListPendingRuns(threshold time.Time) ([]*Run, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	var pending []*Run
	for _, run := range m.runs {
		if run.Status == StatusPending && run.ScheduledFor.Before(threshold) {
			pending = append(pending, run)
		}
	}
	return pending, nil
}

// ListArchivableRuns returns all completed/failed runs older than the threshold
func (m *mockRepository) ListArchivableRuns(threshold time.Time) ([]*Run, error) {
	m.mu.RLock()
	defer m.mu.RUnlock()

	var archivable []*Run
	for _, run := range m.runs {
		if run.Status.Terminal() && run.ScheduledFor.Before(threshold) {
			archivable = append(archivable, run)
		}
	}
	return archivable, nil
}

// Test helper methods

// setCreateRunError injects an error for CreateRun calls
func (m *mockRepository) setCreateRunError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.createRunError = err
}

// getCreateRunCalls returns the list of run IDs passed to CreateRun
func (m *mockRepository) getCreateRunCalls() []string {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return append([]string(nil), m.createRunCalls...)
}

// getRunCount returns the number of stored runs
func (m *mockRepository) getRunCount() int {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return len(m.runs)
}

// getRuns returns all stored runs (for test assertions)
func (m *mockRepository) getRuns() map[string]*Run {
	m.mu.RLock()
	defer m.mu.RUnlock()
	// Return a copy to prevent external modification
	result := make(map[string]*Run, len(m.runs))
	for k, v := range m.runs {
		result[k] = v
	}
	return result
}

// mockConfig implements SchedulerConfig for testing
type mockConfig struct {
	location *time.Location
	jobs     []config.JobConfig
}

// newMockConfig creates a new mock config with the given jobs
func newMockConfig(jobs []config.JobConfig) *mockConfig {
	return &mockConfig{
		location: time.UTC,
		jobs:     jobs,
	}
}

// GetLocation returns the configured location
func (m *mockConfig) GetLocation() (*time.Location, error) {
	return m.location, nil
}

// GetJobs returns the configured jobs
func (m *mockConfig) GetJobs() []config.JobConfig {
	return m.jobs
}

// setLocation sets the timezone location
func (m *mockConfig) setLocation(loc *time.Location) {
	m.location = loc
}

// ============================================================================
// Unit Tests
// ============================================================================

// TestNewScheduler_ValidConfig tests that a valid config creates a scheduler without errors
func TestNewScheduler_ValidConfig(t *testing.T) {
	// Arrange
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	jobs := []config.JobConfig{
		{Name: "test-job", Schedule: "0 * * * *", ChatID: 123, Prompt: "test", Enabled: true},
	}
	cfg := newMockConfig(jobs)

	// Act
	scheduler, err := NewScheduler(cfg, repo, triggerCh)

	// Assert
	require.NoError(t, err)
	require.NotNil(t, scheduler)
	assert.Len(t, scheduler.GetRegistrationErrors(), 0)
}

// TestNewScheduler_NilConfig tests that nil config returns an error
func TestNewScheduler_NilConfig(t *testing.T) {
	// Arrange
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)

	// Act
	scheduler, err := NewScheduler(nil, repo, triggerCh)

	// Assert
	require.Error(t, err)
	assert.Nil(t, scheduler)
	assert.Contains(t, err.Error(), "config cannot be nil")
}

// TestNewScheduler_NilRepo tests that nil repository returns an error
func TestNewScheduler_NilRepo(t *testing.T) {
	// Arrange
	cfg := newMockConfig([]config.JobConfig{})
	triggerCh := make(chan struct{}, 1)

	// Act
	scheduler, err := NewScheduler(cfg, nil, triggerCh)

	// Assert
	require.Error(t, err)
	assert.Nil(t, scheduler)
	assert.Contains(t, err.Error(), "repository cannot be nil")
}

// TestNewScheduler_NilTriggerCh tests that nil trigger channel returns an error
func TestNewScheduler_NilTriggerCh(t *testing.T) {
	// Arrange
	cfg := newMockConfig([]config.JobConfig{})
	repo := newMockRepository()

	// Act
	scheduler, err := NewScheduler(cfg, repo, nil)

	// Assert
	require.Error(t, err)
	assert.Nil(t, scheduler)
	assert.Contains(t, err.Error(), "trigger channel cannot be nil")
}

// TestNewScheduler_InvalidTimezone tests that invalid timezone returns an error
func TestNewScheduler_InvalidTimezone(t *testing.T) {
	// Arrange
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	cfg := &mockConfig{
		location: nil,
		jobs:     []config.JobConfig{},
	}
	// Force GetLocation to return an error by setting a flag
	cfgWithBadLocation := &mockConfigWithBadLocation{mockConfig: cfg}

	// Act
	scheduler, err := NewScheduler(cfgWithBadLocation, repo, triggerCh)

	// Assert
	require.Error(t, err)
	assert.Nil(t, scheduler)
	assert.Contains(t, err.Error(), "invalid timezone")
}

// mockConfigWithBadLocation returns an error from GetLocation
type mockConfigWithBadLocation struct {
	*mockConfig
}

func (m *mockConfigWithBadLocation) GetLocation() (*time.Location, error) {
	return nil, errors.New("unknown timezone")
}

// TestNewScheduler_InvalidCronExpression tests that invalid cron expression is tracked in errors
func TestNewScheduler_InvalidCronExpression(t *testing.T) {
	// Arrange
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	jobs := []config.JobConfig{
		{Name: "bad-job", Schedule: "invalid-cron", ChatID: 123, Prompt: "test", Enabled: true},
	}
	cfg := newMockConfig(jobs)

	// Act
	scheduler, err := NewScheduler(cfg, repo, triggerCh)

	// Assert
	require.NoError(t, err) // Constructor doesn't fail, but tracks errors
	require.NotNil(t, scheduler)
	regErrors := scheduler.GetRegistrationErrors()
	require.Len(t, regErrors, 1)
	assert.Contains(t, regErrors[0].Error(), "failed to register job")
}

// TestNewScheduler_MultipleJobs tests that multiple jobs register successfully
func TestNewScheduler_MultipleJobs(t *testing.T) {
	// Arrange
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	jobs := []config.JobConfig{
		{Name: "job1", Schedule: "0 * * * *", ChatID: 123, Prompt: "test1", Enabled: true},
		{Name: "job2", Schedule: "30 * * * *", ChatID: 456, Prompt: "test2", Enabled: true},
	}
	cfg := newMockConfig(jobs)

	// Act
	scheduler, err := NewScheduler(cfg, repo, triggerCh)

	// Assert
	require.NoError(t, err)
	require.NotNil(t, scheduler)
	assert.Len(t, scheduler.GetRegistrationErrors(), 0)
}

// TestGetRegistrationErrors tests that GetRegistrationErrors returns a copy
func TestGetRegistrationErrors(t *testing.T) {
	// Arrange
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	jobs := []config.JobConfig{
		{Name: "bad-job", Schedule: "invalid", ChatID: 123, Prompt: "test", Enabled: true},
	}
	cfg := newMockConfig(jobs)
	scheduler, _ := NewScheduler(cfg, repo, triggerCh)

	// Act
	errors1 := scheduler.GetRegistrationErrors()
	errors2 := scheduler.GetRegistrationErrors()

	// Assert
	assert.Len(t, errors1, 1)
	assert.Len(t, errors2, 1)
	// Verify it's a copy - modifying one doesn't affect the other
	errors1[0] = nil
	assert.NotNil(t, errors2[0])
}

// TestStartStop_Lifecycle tests that Start and Stop work correctly
func TestStartStop_Lifecycle(t *testing.T) {
	// Arrange
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	jobs := []config.JobConfig{
		{Name: "test-job", Schedule: "0 * * * *", ChatID: 123, Prompt: "test", Enabled: true},
	}
	cfg := newMockConfig(jobs)
	scheduler, err := NewScheduler(cfg, repo, triggerCh)
	require.NoError(t, err)

	// Act
	scheduler.Start()
	time.Sleep(100 * time.Millisecond) // Let it start
	scheduler.Stop()

	// Assert - no panic means success
}

// TestTriggerCallback_CreatesRun tests that callback creates a pending run
func TestTriggerCallback_CreatesRun(t *testing.T) {
	// Arrange
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	job := config.JobConfig{
		Name:          "test-job",
		Schedule:      "* * * * *", // Every minute
		ChatID:        123456,
		Prompt:        "Hello, world!",
		Enabled:       true,
		RunAsSubagent: true,
	}
	cfg := newMockConfig([]config.JobConfig{job})
	scheduler, err := NewScheduler(cfg, repo, triggerCh)
	require.NoError(t, err)

	// Act - Get the callback and execute it directly
	callback := scheduler.createTriggerCallback(job)
	callback()

	// Assert
	assert.Equal(t, 1, repo.getRunCount())
	calls := repo.getCreateRunCalls()
	assert.Len(t, calls, 1)

	// Verify the run was created with correct fields
	run, err := repo.GetRun(calls[0])
	require.NoError(t, err)
	assert.Equal(t, job.ChatID, run.ChatID)
	assert.Equal(t, job.Name, run.JobName)
	assert.Equal(t, StatusPending, run.Status)
	assert.Equal(t, job.Prompt, run.Prompt)
	assert.Equal(t, job.RunAsSubagent, run.RunAsSubagent)
}

// TestTriggerCallback_NotifiesChannel tests that callback notifies the trigger channel
func TestTriggerCallback_NotifiesChannel(t *testing.T) {
	// Arrange
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1)
	job := config.JobConfig{
		Name:     "test-job",
		Schedule: "* * * * *",
		ChatID:   123,
		Prompt:   "test",
		Enabled:  true,
	}
	cfg := newMockConfig([]config.JobConfig{job})
	scheduler, err := NewScheduler(cfg, repo, triggerCh)
	require.NoError(t, err)

	// Act
	callback := scheduler.createTriggerCallback(job)
	callback()

	// Assert - channel should have received a notification
	select {
	case <-triggerCh:
		// Success - notification received
	default:
		t.Fatal("expected notification on trigger channel")
	}
}

// TestTriggerCallback_FullChannelNoBlock tests that full channel doesn't block
func TestTriggerCallback_FullChannelNoBlock(t *testing.T) {
	// Arrange
	repo := newMockRepository()
	triggerCh := make(chan struct{}, 1) // Buffer of 1
	triggerCh <- struct{}{}            // Fill the channel
	job := config.JobConfig{
		Name:     "test-job",
		Schedule: "* * * * *",
		ChatID:   123,
		Prompt:   "test",
		Enabled:  true,
	}
	cfg := newMockConfig([]config.JobConfig{job})
	scheduler, err := NewScheduler(cfg, repo, triggerCh)
	require.NoError(t, err)

	// Act - should not block even though channel is full
	done := make(chan bool, 1)
	go func() {
		callback := scheduler.createTriggerCallback(job)
		callback()
		done <- true
	}()

	// Assert
	select {
	case <-done:
		// Success - callback completed without blocking
	case <-time.After(2 * time.Second):
		t.Fatal("callback blocked on full channel")
	}

	// Verify run was still created despite channel being full
	assert.Equal(t, 1, repo.getRunCount())
}

// TestTriggerCallback_DBError tests that DB error is handled gracefully
func TestTriggerCallback_DBError(t *testing.T) {
	// Arrange
	repo := newMockRepository()
	repo.setCreateRunError(errors.New("database error"))
	triggerCh := make(chan struct{}, 1)
	job := config.JobConfig{
		Name:     "test-job",
		Schedule: "* * * * *",
		ChatID:   123,
		Prompt:   "test",
		Enabled:  true,
	}
	cfg := newMockConfig([]config.JobConfig{job})
	scheduler, err := NewScheduler(cfg, repo, triggerCh)
	require.NoError(t, err)

	// Act - should not panic on DB error
	callback := scheduler.createTriggerCallback(job)
	callback() // Just verify it doesn't panic

	// Assert - no run should be created
	assert.Equal(t, 0, repo.getRunCount())
}
