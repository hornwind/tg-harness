package ctxbuild

import "fmt"

// Sentinel errors. Each carries a self-contained, actionable message so a
// caller (including an LLM agent) can reason about recovery from the text
// alone: what failed, why, and what to do. See .claude/rules/tool-error-messages.md.
var (
	// ErrEmptySystemPrompt is returned when Build is called with no system prompt.
	ErrEmptySystemPrompt = fmt.Errorf(
		"context build failed: system prompt is empty. Provide WithSystemPrompt or WithSystemPromptPath with a valid prompt file",
	)

	// ErrInvalidCompactionPercentage is returned when PrepareCompaction receives percentage <= 0.
	ErrInvalidCompactionPercentage = fmt.Errorf(
		"compaction failed: percentage must be greater than zero. Provide a valid percentage (typically 50-90)",
	)
)

// bucketError creates an actionable error for context-bucket access failures.
// The message names the operation, the chat, the failure, and a recovery hint
// (ensure the chat bucket exists or initialize it).
func bucketError(operation string, chatID int64, cause error) error {
	return fmt.Errorf(
		"%s failed for chat %d: could not open context bucket. Ensure the chat bucket exists or initialize it. Cause: %s",
		operation, chatID, cause,
	)
}

// rulesLoadError creates an actionable error when a rule file cannot be read.
// The message names the file, its directory, the failure, and a recovery hint
// (check file permissions and UTF-8 validity).
func rulesLoadError(filename, rulesDir string, cause error) error {
	return fmt.Errorf(
		"rules load failed: cannot read rule file %q in directory %q. Check file permissions and UTF-8 validity. Cause: %s",
		filename, rulesDir, cause,
	)
}

// storeError creates an actionable error for storage write failures (Set /
// StoreAndSwitchContext). The message names the operation, the chat, the
// key or step that failed, and a recovery hint (retry or verify bucket state).
func storeError(operation string, chatID int64, keyOrStep, cause string) error {
	return fmt.Errorf(
		"%s failed for chat %d: storage write error during %s. Retry or verify bucket state. Cause: %s",
		operation, chatID, keyOrStep, cause,
	)
}
