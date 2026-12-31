package orchestrator

import (
	"fmt"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"github.com/hornwind/tg-harness/internal/models"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// registryBridge is the minimal surface of the tools registry the
// orchestrator needs. Defined locally to avoid an import cycle with
// internal/ai/tools; the ToolExecutor there satisfies it structurally.
type registryBridge interface {
	GetFilteredToolSchemas(excludeTools ...string) []llms.Tool
	GetRepository() models.Repository
	lightweight.ToolExecutor // ProcessToolCall(ctx, tc) (interface{}, error)
}

// Dispatch status values recorded in the per-session registry.
const (
	statusPending = "pending"
	statusDone    = "done"
	statusFailed  = "failed"
)

// promptSummaryLimit bounds the prompt excerpt kept for status display.
// Only the STATUS SUMMARY is bounded; leaf results themselves are always
// returned and recorded verbatim.
const promptSummaryLimit = 200

// dispatchEntry tracks one intercepted delegate_task dispatch.
type dispatchEntry struct {
	ToolCallID    string
	SubagentType  string
	PromptSummary string
	Status        string
	ErrorText     string
	StartedAt     time.Time
}

// dispatchRegistry is the per-session record of delegate_task dispatches.
// It is written by up to maxDispatches parallel tool goroutines and read
// cross-goroutine by the status tool, so every access is mutex-guarded.
type dispatchRegistry struct {
	mu      sync.Mutex
	entries []dispatchEntry
	// maxDispatches caps the session's TOTAL dispatch count: pending, done,
	// and failed dispatches all consume budget.
	maxDispatches int
}

func newDispatchRegistry(maxDispatches int) *dispatchRegistry {
	return &dispatchRegistry{maxDispatches: maxDispatches}
}

// recordStarted enforces the cap and returns a stable index for completion.
// Provider call IDs can repeat across requests in the same session.
func (r *dispatchRegistry) recordStarted(toolCallID, subagentType, promptSummary string) (int, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.entries) >= r.maxDispatches {
		return -1, fmt.Errorf(
			"dispatch cap reached: this orchestration session allows at most %d delegate_task dispatches in total. Re-plan with fewer dispatches, or finish the task with the results you already have",
			r.maxDispatches,
		)
	}
	r.entries = append(r.entries, dispatchEntry{
		ToolCallID:    toolCallID,
		SubagentType:  subagentType,
		PromptSummary: promptSummary,
		Status:        statusPending,
		StartedAt:     time.Now(),
	})
	return len(r.entries) - 1, nil
}

func (r *dispatchRegistry) recordDone(index int) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.entries[index].Status = statusDone
}

// recordFailed stores the error from the forwarded call's return value -
// never anything parsed from the leaf's answer text.
func (r *dispatchRegistry) recordFailed(index int, errText string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.entries[index].Status = statusFailed
	r.entries[index].ErrorText = errText
}

// DispatchSnapshotEntry is a point-in-time copy of one dispatch record.
type DispatchSnapshotEntry struct {
	ToolCallID    string
	SubagentType  string
	PromptSummary string
	Status        string
	ErrorText     string
	StartedAt     time.Time
}

// DispatchSnapshot is the mutex-guarded status view consumed by the status
// tool: session identity plus per-state counts and every dispatch entry.
type DispatchSnapshot struct {
	SessionKey     string
	SessionStartAt time.Time
	Pending        int
	Done           int
	Failed         int
	Entries        []DispatchSnapshotEntry
}

func (r *dispatchRegistry) snapshot(sessionKey string, sessionStartAt time.Time) DispatchSnapshot {
	r.mu.Lock()
	defer r.mu.Unlock()
	snap := DispatchSnapshot{
		SessionKey:     sessionKey,
		SessionStartAt: sessionStartAt,
		Entries:        make([]DispatchSnapshotEntry, 0, len(r.entries)),
	}
	for _, e := range r.entries {
		switch e.Status {
		case statusPending:
			snap.Pending++
		case statusDone:
			snap.Done++
		case statusFailed:
			snap.Failed++
		}
		snap.Entries = append(snap.Entries, DispatchSnapshotEntry(e))
	}
	return snap
}

// sessionExecutor accounts for validated delegate_task calls from an
// orchestration session and its descendants.
type sessionExecutor struct {
	session *Session
	log     *logging.Logger
}

func newSessionExecutor(session *Session) *sessionExecutor {
	return &sessionExecutor{
		session: session,
		log:     logging.GetLogger().WithString("component", "orchestrator"),
	}
}

// interceptDelegateTask applies the session cap and records the admitted call's outcome.
func (e *sessionExecutor) interceptDelegateTask(callID string, args delegatetask.DelegateTaskInput, invoke func() (string, error)) (string, error) {
	dispatchIndex, err := e.session.dispatches.recordStarted(callID, args.SubagentType, summarizePrompt(args.Prompt))
	if err != nil {
		return "", err
	}

	e.log.WithInt64("chat_id", e.session.ChatID).
		WithString("session_id", e.session.Key).
		WithString("tool_call_id", callID).
		WithString("subagent_type", args.SubagentType).
		Info("delegate_task dispatched")

	result, err := invoke()
	if err != nil {
		e.session.dispatches.recordFailed(dispatchIndex, err.Error())
		e.log.WithInt64("chat_id", e.session.ChatID).
			WithString("session_id", e.session.Key).
			WithString("tool_call_id", callID).
			WithString("error_category", lightweight.SafeErrorCategory(err)).
			Warn("delegate_task dispatch failed")
		return result, err
	}

	e.session.dispatches.recordDone(dispatchIndex)
	e.log.WithInt64("chat_id", e.session.ChatID).
		WithString("session_id", e.session.Key).
		WithString("tool_call_id", callID).
		Info("delegate_task dispatch completed")
	return result, nil
}

// summarizePrompt keeps a bounded excerpt of the prompt for status display;
// the full prompt always travels in the forwarded call.
func summarizePrompt(prompt string) string {
	if len(prompt) <= promptSummaryLimit {
		return prompt
	}
	return prompt[:promptSummaryLimit]
}
