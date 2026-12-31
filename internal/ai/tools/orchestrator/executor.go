package orchestrator

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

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
	entries map[string]*dispatchEntry
	order   []string // insertion order, for deterministic snapshots
	// maxDispatches caps the session's TOTAL dispatch count: pending, done,
	// and failed dispatches all consume budget.
	maxDispatches int
}

func newDispatchRegistry(maxDispatches int) *dispatchRegistry {
	return &dispatchRegistry{
		entries:       make(map[string]*dispatchEntry),
		maxDispatches: maxDispatches,
	}
}

// recordStarted is the check-then-act cap gate: deciding and recording in
// one mutex-protected section is what stops parallel goroutines from
// overshooting the cap.
func (r *dispatchRegistry) recordStarted(toolCallID, subagentType, promptSummary string) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.order) >= r.maxDispatches {
		return fmt.Errorf(
			"dispatch cap reached: this orchestration session allows at most %d delegate_task dispatches in total. Re-plan with fewer dispatches, or finish the task with the results you already have",
			r.maxDispatches,
		)
	}
	r.entries[toolCallID] = &dispatchEntry{
		ToolCallID:    toolCallID,
		SubagentType:  subagentType,
		PromptSummary: promptSummary,
		Status:        statusPending,
		StartedAt:     time.Now(),
	}
	r.order = append(r.order, toolCallID)
	return nil
}

func (r *dispatchRegistry) recordDone(toolCallID string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if e, ok := r.entries[toolCallID]; ok {
		e.Status = statusDone
	}
}

// recordFailed stores the error from the forwarded call's return value -
// never anything parsed from the leaf's answer text.
func (r *dispatchRegistry) recordFailed(toolCallID string, errText string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if e, ok := r.entries[toolCallID]; ok {
		e.Status = statusFailed
		e.ErrorText = errText
	}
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
		Entries:        make([]DispatchSnapshotEntry, 0, len(r.order)),
	}
	for _, id := range r.order {
		e := r.entries[id]
		switch e.Status {
		case statusPending:
			snap.Pending++
		case statusDone:
			snap.Done++
		case statusFailed:
			snap.Failed++
		}
		snap.Entries = append(snap.Entries, DispatchSnapshotEntry{
			ToolCallID:    e.ToolCallID,
			SubagentType:  e.SubagentType,
			PromptSummary: e.PromptSummary,
			Status:        e.Status,
			ErrorText:     e.ErrorText,
			StartedAt:     e.StartedAt,
		})
	}
	return snap
}

// sessionExecutor wraps the registry's tool executor for one orchestration
// session. It is the ToolExecutor the session's lightweight-agent is built
// with, so both inline and parallel dispatch paths pass through it. Only
// delegate_task calls are intercepted (fork guard, dispatch cap, status
// tracking); everything else forwards unchanged.
type sessionExecutor struct {
	bridge  registryBridge
	session *Session
	log     *logging.Logger
}

func newSessionExecutor(session *Session, bridge registryBridge) *sessionExecutor {
	return &sessionExecutor{
		bridge:  bridge,
		session: session,
		log:     logging.GetLogger().WithString("component", "orchestrator"),
	}
}

// Compile-time guarantee the executor is usable as the session agent's
// ToolExecutor.
var _ lightweight.ToolExecutor = (*sessionExecutor)(nil)

// delegateTaskArgs mirrors the delegate_task input contract.
type delegateTaskArgs struct {
	Prompt       string `json:"prompt"`
	SubagentType string `json:"subagent_type"`
	ForkContext  bool   `json:"fork_context"`
}

// ProcessToolCall intercepts delegate_task and forwards everything else.
func (e *sessionExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	if tc.FunctionCall == nil || tc.FunctionCall.Name != "delegate_task" {
		return e.bridge.ProcessToolCall(ctx, tc)
	}
	return e.interceptDelegateTask(ctx, tc, func() (any, error) { return e.bridge.ProcessToolCall(ctx, tc) })
}

// interceptDelegateTask applies the fork guard and the dispatch cap, then
// forwards the call and records its outcome. The context is forwarded
// untouched so session cancellation reaches the running leaf.
func (e *sessionExecutor) interceptDelegateTask(ctx context.Context, tc llms.ToolCall, invoke func() (any, error)) (interface{}, error) {
	var args delegateTaskArgs
	if err := json.Unmarshal([]byte(tc.FunctionCall.Arguments), &args); err != nil {
		return nil, fmt.Errorf(
			"delegate_task call %s: the arguments are not valid JSON (%v). Resubmit with a valid JSON object containing a non-empty prompt",
			tc.ID, err,
		)
	}
	if args.ForkContext {
		// Honest refusal, not a silent rewrite: under the session's
		// synthetic request ID a forked leaf would resolve a chat ID and
		// read main chat history into the orchestration.
		return nil, fmt.Errorf(
			"delegate_task call %s: fork_context is disabled during orchestration; resubmit without it",
			tc.ID,
		)
	}

	if err := e.session.dispatches.recordStarted(tc.ID, args.SubagentType, summarizePrompt(args.Prompt)); err != nil {
		return nil, err
	}

	e.log.WithInt64("chat_id", e.session.ChatID).
		WithString("session_id", e.session.Key).
		WithString("tool_call_id", tc.ID).
		WithString("subagent_type", args.SubagentType).
		Info("delegate_task dispatched")

	result, err := invoke()
	if err != nil {
		e.session.dispatches.recordFailed(tc.ID, err.Error())
		e.log.WithInt64("chat_id", e.session.ChatID).
			WithString("session_id", e.session.Key).
			WithString("tool_call_id", tc.ID).
			WithString("error_category", lightweight.SafeErrorCategory(err)).
			Warn("delegate_task dispatch failed")
		return result, err
	}

	e.session.dispatches.recordDone(tc.ID)
	e.log.WithInt64("chat_id", e.session.ChatID).
		WithString("session_id", e.session.Key).
		WithString("tool_call_id", tc.ID).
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

// snapshot returns the mutex-guarded status view of the session's
// dispatches.
func (e *sessionExecutor) snapshot() DispatchSnapshot {
	return e.session.dispatches.snapshot(e.session.Key, e.session.StartedAt)
}
