// Package orchestrator implements asynchronous orchestration sessions: a
// chat-level conversation-continuation mechanism where the model fans work
// out to subagents and the result is delivered later. At most one session
// is active per chat. Sessions are ephemeral: nothing survives a process
// restart, and compaction archive files are artifacts, not recovery state.
package orchestrator

import (
	"context"
	"encoding/json"
	"fmt"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"slices"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	// cleanupInterval is how often the sweeper looks for leaked semaphore
	// entries.
	cleanupInterval = 10 * time.Minute

	// cleanupAge is the idle age a semaphore entry must reach before the
	// sweeper may reclaim it.
	cleanupAge = 1 * time.Hour
)

// orchestratorExcludedTools is the session's own toolset exclusion: the
// orchestrator toolset never contains itself or the control tools (a
// session cannot status or stop itself), nor the resource-heavy tools.
// delegate_task is deliberately INCLUDED - it is the delegation channel.
// attach_files is excluded because a session carries its own request ID and
// its delivery path never drains attachment state: the tool would confirm
// success while the attachments are silently dropped.
var orchestratorExcludedTools = []string{
	"agent",
	"aletheia_solve",
	"image_generation",
	"context_compaction",
	"orchestrator_status",
	"orchestrator_stop",
	"attach_files",
	"send_message",
	"send_sticker",
	// Graph memory tools are main-conversation-only by default: the session
	// surface's scope is non-main, so their schemas stay off the wire too.
	// graph_memory.allow_delegated removes them from the session's effective
	// exclusion (see excludedToolsFor) and lets the session run them.
	"add_memory",
	"search_nodes",
	"search_memory_facts",
	"get_episodes",
	"delete_entity_edge",
	"get_episode_entities",
	"delete_episode",
	"add_triplet",
	"delete_entity_node",
}

// excludedToolsFor returns the session toolset exclusion for the given
// graph-tools policy: the package list, without the graph memory tools when
// the configuration allows them on delegated surfaces. The result never
// aliases the package list.
func excludedToolsFor(graphToolsAllowed bool) []string {
	if !graphToolsAllowed {
		return slices.Clone(orchestratorExcludedTools)
	}
	return graphtools.WithoutGraphTools(orchestratorExcludedTools)
}

// ExcludedTools returns a clone of the session toolset exclusion for the
// current configuration. The deferred-tool scope helper consumes it.
func ExcludedTools() []string {
	return excludedToolsFor(graphtools.DelegatedAllowed())
}

// orchestratorFileReadTools backs the containment warning when the session
// toolset cannot read compaction archives back. A local copy, not the
// concurrency-safety parallel list: that list answers "safe to run in
// parallel", a different question from "can read files".
var orchestratorFileReadTools = []string{
	"head_file",
	"tail_file",
	"read_file_lines",
	"read_file",
	"read_multiple_files",
}

// Tool is the orchestrator: per-chat semaphores, the in-flight session
// map, the crash-leak sweeper, and the agent tool surface that spawns
// orchestration sessions.
type Tool struct {
	// bridge is the registry executor surface; nil disables session
	// spawning (used by control-tool unit tests).
	bridge registryBridge

	// semaphores maps chatID -> *semaphoreEntry; capacity-1 channels
	// enforce one active session per chat.
	semaphores sync.Map

	// cleanupMu coordinates semaphore creation with the sweeper so the two
	// cannot race (TOCTOU-safe by construction).
	cleanupMu sync.Mutex

	// inFlight holds the active session per chat. Read cross-goroutine by
	// the status and stop tools, so all access goes through the helpers.
	inFlight   map[int64]*Session
	inFlightMu sync.Mutex

	// wg tracks the sweeper and session goroutines for graceful shutdown.
	wg sync.WaitGroup

	// stopCleanup terminates the sweeper goroutine.
	stopCleanup chan struct{}

	// offerCarriage delivers terminal envelopes to the chat queues; a seam
	// for tests.
	offerCarriage func(chatID int64, c *models.Carriage, toOutputs bool) error

	// resolveBackend picks the session backend; a seam for tests.
	resolveBackend func(core.AgentBackendOptions) (sessionBackend, error)

	// deliveryBackoff paces full-queue retries.
	deliveryBackoff time.Duration

	log *logging.Logger
}

// NewTool creates the orchestrator bound to the registry bridge and starts
// the crash-leak sweeper.
func NewTool(bridge registryBridge) *Tool {
	t := &Tool{
		bridge:          bridge,
		inFlight:        make(map[int64]*Session),
		stopCleanup:     make(chan struct{}),
		offerCarriage:   queueOffer,
		resolveBackend:  defaultResolveBackend,
		deliveryBackoff: 2 * time.Second,
		log:             logging.GetLogger().WithString("component", "orchestrator"),
	}
	t.startCleanup()
	return t
}

func (t *Tool) Name() string { return "agent" }

func (t *Tool) Description() string {
	return `Launch an asynchronous orchestration session for research, complex, multi-step, or long-running work.
The session plans, fans subtasks out to delegate_task subagents (multiple per round, in parallel), tracks their completion, and compacts its own history when needed.
Unlike delegate_task, this call does NOT wait: it returns immediately with a session identifier, and the final result is delivered to the chat later as a separate message.
Use orchestrator_status to inspect progress and orchestrator_stop to cancel the session.
The 'prompt' must fully describe the objective and constraints. Include the IDs of any tasks you are handing off.
Use TaskUpdate to set owner to "agent-orchestrator" for these tasks. To add work during the session, assign new tasks to the same owner with self-contained descriptions.
The orchestrator checks TaskList between rounds and before finishing. After the session ends, check TaskList for missed assignments and unfinished work returned to owner "main".`
}

func (t *Tool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"prompt": map[string]any{
						"type":        "string",
						"description": "The complete orchestration objective: what to accomplish, constraints, and what the final answer must contain. This is the session's only instruction.",
					},
				},
				"required": []string{"prompt"},
			},
		},
	}
}

// ValidateParameters requires a non-empty prompt string.
func (t *Tool) ValidateParameters(params map[string]any) error {
	prompt, ok := params["prompt"].(string)
	if !ok || prompt == "" {
		return fmt.Errorf("prompt is required and must be a non-empty string")
	}
	return nil
}

func (t *Tool) HasRequestScopedState() bool { return false }

// orchestratorInput is the agent tool's input contract: a prompt only.
type orchestratorInput struct {
	Prompt string `json:"prompt"`
}

// Result vocabularies for tool_calls_total. Every non-nil-error exit keeps
// the universal error value; these refine the nil-error exits only.
// resultNoSession is shared by both control tools.
const (
	resultStarted   metrics.ToolResult = "started"
	resultDeclined  metrics.ToolResult = "declined"
	resultRunning   metrics.ToolResult = "running"
	resultNoSession metrics.ToolResult = "no_session"
	resultRequested metrics.ToolResult = "requested"
)

// Call validates the request, takes the chat's session slot, spawns the
// session goroutine, and returns the acknowledgment. Everything after the
// ack happens asynchronously.
func (t *Tool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	// 1. Parse and validate input.
	var params orchestratorInput
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return "", fmt.Errorf("agent tool: the arguments are not valid JSON (%v). Resubmit with a valid JSON object containing a non-empty prompt", err)
	}
	if err := t.ValidateParameters(map[string]any{"prompt": params.Prompt}); err != nil {
		return "", err
	}

	// 2. Resolve the chat from request state only.
	chatID, ok := requeststate.GetChatIDFromContext(ctx)
	if !ok {
		return "", fmt.Errorf(
			"agent tool: no chat ID in the request state. Orchestration can only start inside a chat request; this indicates a wiring defect in the calling environment, not a mistake in the tool arguments",
		)
	}

	// 3. Load the orchestrator config lazily, one read per call.
	cfg := orchestratorConfig()

	// 4. One active session per chat.
	entry, acquired := t.tryAcquire(chatID)
	if !acquired {
		activeKey := "unknown"
		if active, found := t.get(chatID); found {
			activeKey = active.Key
		}
		callResult = resultDeclined
		return fmt.Sprintf(
			"an orchestration session (%s) is already active in this chat. Wait for it to complete, or stop it with orchestrator_stop before starting another",
			activeKey,
		), nil
	}

	// 5-6. Build and spawn the session on a cancel-only background context
	// with a synthetic request ID.
	sessionCtx, cancel := newSessionContext(chatID)
	sessionCtx = delegatetask.InheritDepth(sessionCtx, ctx)
	s := &Session{
		Key:        newSessionKey(chatID),
		ChatID:     chatID,
		cancel:     cancel,
		StartedAt:  time.Now(),
		dispatches: newDispatchRegistry(cfg.MaxSubagents),
		semEntry:   entry,
	}
	t.put(s)

	t.log.WithInt64("chat_id", chatID).
		WithString("session_id", s.Key).
		Info("orchestration session started")

	sessionCtx = withSessionActor(sessionCtx, s.Key)

	// The session registers and spawns before the ack returns; an instantly
	// failing session may deliver its failure envelope before the main
	// model relays the ack. The ordering of the two user-visible messages
	// is not guaranteed; benign.
	t.wg.Go(func() {
		t.runSession(sessionCtx, s, params.Prompt, cfg)
	})

	// 7. Acknowledge.
	callResult = resultStarted
	return fmt.Sprintf("orchestration %s started; the result will be delivered to this chat when the session completes", s.Key), nil
}

// withSessionActor labels the session context with the session key so the
// session's tool calls attribute to it; delegate_task dispatches inside
// the session overwrite this with their own subagent type at the
// delegatetask injection site.
func withSessionActor(ctx context.Context, key string) context.Context {
	return requeststate.WithActor(ctx, key)
}

// orchestratorConfig reads the orchestrator config lazily. With no global
// configuration present the built-in defaults apply, so a missing config
// never disables orchestration silently.
func orchestratorConfig() config.OrchestratorConfig {
	if cfg := config.GetConfig(); cfg != nil {
		return *cfg.GetOrchestratorConfig()
	}
	return config.DefaultOrchestratorConfig()
}

// get returns the active session for a chat, if any.
func (t *Tool) get(chatID int64) (*Session, bool) {
	t.inFlightMu.Lock()
	defer t.inFlightMu.Unlock()
	s, ok := t.inFlight[chatID]
	return s, ok
}

// put registers a session as the active one for its chat.
func (t *Tool) put(s *Session) {
	t.inFlightMu.Lock()
	defer t.inFlightMu.Unlock()
	t.inFlight[s.ChatID] = s
}

// remove drops the active session for a chat.
func (t *Tool) remove(chatID int64) {
	t.inFlightMu.Lock()
	defer t.inFlightMu.Unlock()
	delete(t.inFlight, chatID)
}

// Stop cancels all in-flight sessions and terminates the sweeper. Call
// during application shutdown for graceful termination.
func (t *Tool) Stop() {
	t.inFlightMu.Lock()
	for chatID, s := range t.inFlight {
		s.cancel()
		delete(t.inFlight, chatID)
		t.log.WithInt64("chat_id", chatID).
			WithString("session_id", s.Key).
			Info("canceled in-flight orchestrator session during shutdown")
	}
	t.inFlightMu.Unlock()

	close(t.stopCleanup)
	t.wg.Wait()
}
