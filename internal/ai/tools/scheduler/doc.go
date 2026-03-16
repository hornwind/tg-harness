// Package scheduler provides the schedule_reminder LangChain tool for creating deferred reminders.
//
// # Overview
//
// The schedule_reminder tool allows the LLM to schedule one-shot runs (reminders) via natural
// language requests like "remind me in 2 hours to check the weather". It integrates with the
// cron system's Scheduler and Controller components.
//
// # Tool Parameters
//
//   - delay (string, required): Go duration string until reminder. Supports standard formats
//     ("30s", "5m", "2h", "1h30m") and day suffix ("1d" = 24h, "7d" = 168h).
//   - message (string, required): The reminder message or prompt to send.
//   - run_as_subagent (boolean, optional): If true, runs as subagent with tools; if false
//     (default), sends prompt directly to LLM.
//
// # Duration Formats
//
// Standard Go durations are parsed via time.ParseDuration:
//   - "30s" - 30 seconds
//   - "5m" - 5 minutes
//   - "2h" - 2 hours
//   - "1h30m" - 1 hour 30 minutes
//
// Day suffix is also supported (integer days only):
//   - "1d" - 24 hours
//   - "7d" - 168 hours (1 week)
//
// Maximum allowed duration is 8760h (1 year).
//
// # Execution Modes
//
// When run_as_subagent=false (default):
//   - Prompt sent to LLM via queuepool
//   - Simple prompt/response flow
//   - Best for simple reminders without tool requirements
//
// When run_as_subagent=true:
//   - Create subagent instance with tool access
//   - Execute via AgentPool with tool-calling capability
//   - Best for reminders that need to perform actions
//
// # Architecture
//
// The tool uses dependency injection to receive:
//   - Repository: For accessing ContextBucket per chat
//   - Trigger channel: To notify Controller of new runs (non-blocking)
//
// This pattern breaks import cycles with the parent tools and cron packages.
//
// # Security
//
// ChatID is extracted from execution context (not parameters) to prevent spoofing.
// The tool can only create runs for the chat it's currently serving.
package scheduler
