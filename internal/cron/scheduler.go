package cron

import (
	"errors"
	"fmt"
	"strconv"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	cron "github.com/netresearch/go-cron"
)

var log = logging.GetLogger().WithString("component", "scheduler")

var (
	globalTriggerCh chan struct{}
	triggerChMu     sync.RWMutex
)

// SetTriggerChan sets the global trigger channel for schedule_reminder tool.
// Called during controller initialization.
func SetTriggerChan(ch chan struct{}) {
	triggerChMu.Lock()
	defer triggerChMu.Unlock()
	globalTriggerCh = ch
}

// GetTriggerChan returns the global trigger channel.
// Returns nil if cron system not initialized.
func GetTriggerChan() chan<- struct{} {
	triggerChMu.RLock()
	defer triggerChMu.RUnlock()
	return globalTriggerCh
}

// SchedulerConfig is satisfied by *config.CronTasksConfig.
type SchedulerConfig interface {
	// GetLocation returns the timezone location for cron schedule evaluation.
	GetLocation() (*time.Location, error)
	// GetJobs returns the list of cron job configurations.
	GetJobs() []config.JobConfig
}

// RunRepository defines the interface for persisting Run records.
// This interface is minimal - the scheduler only needs CreateRun.
// The controller uses models.RunBucket directly for read operations.
type RunRepository interface {
	// CreateRun persists a new run record.
	CreateRun(run *Run) error
}

// Scheduler manages scheduled cron jobs for the cron-task system.
// It coordinates job registration, execution, and lifecycle management
// using the go-cron library.
type Scheduler struct {
	cron               *cron.Cron
	entryIDs           map[string]cron.EntryID
	triggerCh          chan struct{}
	config             SchedulerConfig
	repo               RunRepository
	mu                 sync.RWMutex
	registrationErrors []error
}

// NewScheduler creates a new Scheduler instance with the provided configuration.
// It validates inputs, initializes the go-cron instance with the configured timezone,
// and registers all jobs defined in the configuration.
//
// Parameters:
//   - cfg: Scheduler configuration containing job definitions and settings
//   - repo: Repository for persisting run state (must implement RunRepository)
//   - triggerCh: Channel for triggering immediate scheduler checks (non-blocking send expected)
//
// Returns:
//   - *Scheduler: Initialized scheduler instance
//   - error: Non-nil if validation fails or initialization errors occur
func NewScheduler(cfg SchedulerConfig, repo RunRepository, triggerCh chan struct{}) (*Scheduler, error) {
	// Validate nil inputs
	if cfg == nil {
		return nil, errors.New("scheduler: config cannot be nil")
	}
	if repo == nil {
		return nil, errors.New("scheduler: repository cannot be nil")
	}
	if triggerCh == nil {
		return nil, errors.New("scheduler: trigger channel cannot be nil")
	}

	// Parse timezone from config
	location, err := cfg.GetLocation()
	if err != nil {
		return nil, fmt.Errorf("invalid timezone: %w", err)
	}

	// Create go-cron instance with location option
	cronInstance := cron.New(cron.WithLocation(location))

	// Initialize scheduler struct
	s := &Scheduler{
		cron:               cronInstance,
		repo:               repo,
		entryIDs:           make(map[string]cron.EntryID),
		registrationErrors: make([]error, 0),
		triggerCh:          triggerCh,
		config:             cfg,
	}

	// Register jobs from configuration
	s.registerJobs(cfg.GetJobs())

	return s, nil
}

// registerJobs iterates through job configurations and registers each one.
// Failed registrations are logged and tracked in registrationErrors.
// The scheduler continues to register remaining jobs even if some fail.
func (s *Scheduler) registerJobs(jobs []config.JobConfig) {
	for _, job := range jobs {
		// Skip disabled jobs
		if !job.Enabled {
			log.WithString("job", job.Name).Info("skipping disabled job")
			continue
		}

		// Create callback for this job
		callback := s.createTriggerCallback(job)

		// Register with go-cron
		entryID, err := s.cron.AddFunc(job.Schedule, callback)
		if err != nil {
			regErr := fmt.Errorf("failed to register job %q: %w", job.Name, err)
			log.WithString("job", job.Name).WithError(err).Error("job registration failed")
			s.mu.Lock()
			s.registrationErrors = append(s.registrationErrors, regErr)
			s.mu.Unlock()
			continue
		}

		// Store entry ID
		s.mu.Lock()
		s.entryIDs[job.Name] = entryID
		s.mu.Unlock()

		log.WithString("job", job.Name).
			WithString("schedule", job.Schedule).
			Info("job registered")
	}
}

// RegisterDreamingJobs registers one cron entry per configured dreaming job
// with the deterministic dreaming:<chatID> job name, riding the same
// AddFunc/createTriggerCallback path as ordinary jobs. Chat IDs arrive
// canonical and schedules carry their own TZ, both enforced at config load;
// a violation here is a startup error surfaced through the caller's error
// path rather than a silently skipped entry.
func (s *Scheduler) RegisterDreamingJobs(jobs []config.DreamingJobConfig) error {
	for _, job := range jobs {
		jobConfig, err := dreamingJobConfig(job)
		if err != nil {
			return err
		}
		callback := s.createTriggerCallback(jobConfig)
		entryID, err := s.cron.AddFunc(jobConfig.Schedule, callback)
		if err != nil {
			return fmt.Errorf("failed to register dreaming job %q: %w", jobConfig.Name, err)
		}
		s.mu.Lock()
		s.entryIDs[jobConfig.Name] = entryID
		s.mu.Unlock()

		log.WithString("job", jobConfig.Name).
			WithString("schedule", jobConfig.Schedule).
			Info("dreaming job registered")
	}
	return nil
}

// dreamingJobConfig maps one dreaming job to the scheduler's job shape. The
// run is silent and marked RunAsSubagent so dispatch reaches the fork where
// dreaming runs are routed; the dreaming coordinator owns its own timeout,
// so no job timeout is set.
func dreamingJobConfig(job config.DreamingJobConfig) (config.JobConfig, error) {
	chatID, err := strconv.ParseInt(job.ChatID, 10, 64)
	if err != nil {
		return config.JobConfig{}, fmt.Errorf("dreaming job chat ID %q is not a decimal int64: %w", job.ChatID, err)
	}
	return config.JobConfig{
		Enabled:       true,
		RunAsSubagent: true,
		Silent:        true,
		ChatID:        chatID,
		Name:          config.DreamingJobName(job.ChatID),
		Schedule:      job.Schedule,
	}, nil
}

// createTriggerCallback returns a function that creates a pending Run
// when the cron job fires. The callback is non-blocking and handles
// errors gracefully by logging them.
func (s *Scheduler) createTriggerCallback(job config.JobConfig) func() {
	return func() {
		jobLog := log.WithString("job", job.Name)

		now := time.Now()

		// Create pending run
		run := &Run{
			ChatID:        job.ChatID,
			JobName:       job.Name,
			Status:        StatusPending,
			Prompt:        job.Prompt,
			RunAsSubagent: job.RunAsSubagent,
			Agent:         job.Agent,
			ForkContext:   job.ForkContext,
			Silent:        job.Silent,
			ScheduledFor:  now,
			CreatedAt:     now,
		}

		// Persist the run
		if err := s.repo.CreateRun(run); err != nil {
			jobLog.WithError(err).Error("failed to create run")
			return
		}

		jobLog.WithString("run_id", run.ID).Info("run created")

		// Non-blocking notify
		select {
		case s.triggerCh <- struct{}{}:
			// Notification sent
		default:
			// Channel full, controller will poll on next interval
			jobLog.Warn("trigger channel full, notification skipped")
		}
	}
}

// GetRegistrationErrors returns a copy of errors that occurred during
// job registration. This allows monitoring systems to detect configuration
// issues without accessing internal state directly.
//
// Returns a copy to prevent external modification of the internal slice.
func (s *Scheduler) GetRegistrationErrors() []error {
	s.mu.RLock()
	defer s.mu.RUnlock()

	// Return a copy to prevent external modification
	return append([]error(nil), s.registrationErrors...)
}

// Start begins the cron scheduler. Jobs will start firing according
// to their schedules. This method is non-blocking.
func (s *Scheduler) Start() {
	s.cron.Start()
	log.WithInt("jobs_registered", len(s.entryIDs)).Info("scheduler started")
}

// Stop gracefully shuts down the scheduler. It waits for any currently
// running job callbacks to complete before returning.
func (s *Scheduler) Stop() {
	ctx := s.cron.Stop()
	<-ctx.Done()
	log.Info("scheduler stopped")
}
