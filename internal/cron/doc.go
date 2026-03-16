// Package cron provides a scheduled task execution system for the Telegram bot.
//
// The package implements a two-component architecture:
//   - Scheduler: Registers cron jobs and creates pending Run records when jobs fire
//   - Controller: Polls for pending runs, executes them via AgentPool, archives completed runs
//
// # Run Lifecycle
//
//  1. Job fires in Scheduler → Creates Run with StatusPending
//  2. Controller polls → Finds pending run → Marks as StatusRunning
//  3. Controller executes run:
//     - Subagent flow: Uses lightweight-agent with tool access
//     - Direct flow: Submits prompt to LLM queue (fire-and-forget)
//  4. On completion → Marks as StatusCompleted or StatusFailed
//  5. Archiver moves old runs to JSONL files, deletes from storage
//
// # Configuration
//
// Cron requires CronTasksConfig in the main config:
//   - enabled: bool - Master switch for cron system
//   - timezone: string - IANA timezone for schedule evaluation
//   - controller_interval: duration - How often to poll for pending runs
//   - archive_dir: string - Directory for JSONL archive files
//   - jobs: list of CronJobConfig with name, schedule, chat_id, prompt
//
// # Usage
//
// The package is initialized via the main application startup:
//
//	triggerCh := make(chan struct{}, 1)
//	controller := cron.NewController(...)
//	scheduler := cron.NewScheduler(...)
//	controller.Start(ctx)
//	scheduler.Start()
//
// # Graceful Degradation
//
// If cron initialization fails, the bot continues operating without scheduled tasks.
// The schedule_reminder tool returns an error if cron is unavailable.
package cron
