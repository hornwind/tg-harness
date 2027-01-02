// Package delegatetask provides a tool for spawning specialized AI subagents.
// This tool enables AI agents to delegate work to specialized subagents with configurable behaviors.
//
// # Architecture
//
// The delegatetask integrates with the ToolExecutor to enable recursive tool calling
// patterns where an AI agent can delegate work to specialized subagents.
//
// # Import Cycle Avoidance
//
// This package defines local interfaces (langchainToolCore, toolSchemaProvider)
// to avoid an import cycle with internal/ai/tools. The tools package imports
// delegatetask for registration, so delegatetask cannot import tools.
//
// # Usage
//
// The delegate_task tool is registered with the LangChainToolRegistry and can be invoked
// by AI agents through the standard tool calling interface.
package delegatetask

import (
	"cmp"
	"context"
	json "encoding/json/v2"
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/sessionrewrite"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
	"slices"
)

// langchainToolCore defines the core methods for a LangChain tool.
// This local definition avoids an import cycle with internal/ai/tools.
type langchainToolCore interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
}

// toolSchemaProvider defines the interface for getting filtered tool schemas.
// This local definition avoids an import cycle with internal/ai/tools.
// The ToolExecutor in internal/ai/tools implements this interface.
type toolSchemaProvider interface {
	GetFilteredToolSchemas(excludeTools ...string) []llms.Tool
	GetRepository() models.Repository
	lightweight.ToolExecutor // Embed the executor interface for agent compatibility
}

// Compile-time interface verification ensures delegateTaskTool implements langchainToolCore.
var _ langchainToolCore = (*delegateTaskTool)(nil)

// constructionMode identifies which subagent context construction a fork
// request actually produced: a real fork when the shared prefix was built,
// or the isolated minimal context when any fallback fired. Request-level
// selection (tools, executor, backend) must key on this value rather than on
// the fork_context flag, because a fork request can degrade to the isolated
// construction without the caller knowing.
type constructionMode int

const (
	// constructionFork means a Ready shared prefix was built and the
	// subagent suffix was appended to it.
	constructionFork constructionMode = iota
	// constructionIsolated means the minimal standalone context was used,
	// either because it was requested or because a fork fallback fired.
	constructionIsolated
)

// delegate_task result vocabulary for metrics.ToolCallsTotal. The universal
// error value comes from metrics; the single success value marks a Call that
// returned a leaf answer. The counter's defer registers at Call entry, before
// the JSON parse, so pre-submission failures are observed too - unlike the
// subagent_duration_seconds histogram, whose defer registers after the pool
// submission.
const (
	resultCompleted metrics.ToolResult = "completed"
)

// resolveTimeout reads the configured delegate_task timeout lazily. Valid
// values pass through (the config accessor already enforces the 60m floor
// with a warning); a parse failure or missing configuration falls back to
// the 70m default so a broken config value never disables delegation.
func resolveTimeout(log *logging.Logger) time.Duration {
	cfg := config.GetConfig()
	if cfg == nil {
		return fallbackTimeout
	}
	timeout, err := cfg.GetDelegateTaskConfig().GetTimeout()
	if err != nil {
		log.WithString("error_category", lightweight.SafeErrorCategory(err)).
			WithString("component", "delegatetask").
			WithString("configured", cfg.GetDelegateTaskConfig().Timeout).
			Warn("configured delegate_task timeout is invalid; falling back to the 70m default")
		return fallbackTimeout
	}
	return timeout
}

// buildAgentTask assembles the pool task for one leaf run. The timeout is
// applied here AND as the tool cap around the submission: the two wraps
// must carry the same value or the tighter one silently wins.
func buildAgentTask(agent agentpool.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption, timeout time.Duration) *agentpool.AgentTask {
	return &agentpool.AgentTask{
		Agent:      agent,
		History:    history,
		LLMOptions: llmOpts,
		Timeout:    timeout,
	}
}

// withLeafActor labels the leaf context with this run's subagent type so
// the leaf's tool calls attribute to it, overwriting any actor inherited
// from the caller (e.g. an orchestrator session); nested spawns always
// report the innermost agent.
func withLeafActor(ctx context.Context, subagentType string) context.Context {
	return requeststate.WithActor(ctx, cmp.Or(subagentType, "general_purpose"))
}

// imageGenerationToolName is the one excluded tool that delegate-task fork
// mode is explicitly allowed to execute.
const imageGenerationToolName = "image_generation"

// leafExcludedTools returns the tool names withheld from delegate_task
// leaves. The shared subagent exclusion list is the base; the graph memory
// tools leave it only when the configuration allows them on delegated
// surfaces. The result must be treated as read-only: with the switch off it
// is the shared package list itself, with the switch on a fresh copy of it.
func leafExcludedTools(graphToolsAllowed bool) []string {
	if !graphToolsAllowed {
		return lightweight.SubagentExcludedTools
	}
	return graphtools.WithoutGraphTools(lightweight.SubagentExcludedTools)
}

// forkGuardExcludedTools derives the fork execution guard's effective list
// from the leaf basis by removing only image_generation. The basis is never
// mutated; the result is a fresh slice. The graph-tools switch is already
// applied by leafExcludedTools before this narrowing.
func forkGuardExcludedTools(excluded []string) []string {
	effective := make([]string, 0, len(excluded))
	for _, name := range excluded {
		if name == imageGenerationToolName {
			continue
		}
		effective = append(effective, name)
	}
	return effective
}

// leafBackend is everything the leaf construction and its observability need
// from a resolved backend, kept minimal so tests can supply their own.
type leafBackend interface {
	GetLLM() llms.Model
	GetContextLength() int
	GetName() string
	GetThinkingMode() llms.ThinkingMode
	GetMaxTokens() int
	CoreBackend() *core.Backend
	sampling() core.ScaledParameters
}

// backendAccessor supplies the backend for one effective execution mode.
type backendAccessor func() (leafBackend, error)

// backendHandle adapts the registry's concrete backend type to leafBackend;
// the registry's GetLLM returns its concrete LLM type rather than the
// interface the leaf construction consumes.
type backendHandle struct {
	backend *core.Backend
	params  core.ScaledParameters
}

func (h backendHandle) GetLLM() llms.Model                 { return h.backend.GetLLM() }
func (h backendHandle) GetContextLength() int              { return h.backend.GetContextLength() }
func (h backendHandle) GetName() string                    { return h.backend.GetName() }
func (h backendHandle) GetThinkingMode() llms.ThinkingMode { return h.backend.GetThinkingMode() }
func (h backendHandle) GetMaxTokens() int                  { return h.backend.GetMaxTokens() }
func (h backendHandle) CoreBackend() *core.Backend         { return h.backend }
func (h backendHandle) sampling() core.ScaledParameters    { return h.params }

func isolatedBackend(agentName string, purpose models.ModelPurpose) (leafBackend, error) {
	backend, err := core.GetBackendRegistry().ResolveAgentBackend(core.AgentBackendOptions{
		AgentName:       agentName,
		FilePurpose:     purpose,
		FallbackPurpose: models.ModelPurposeAgent,
	})
	if err != nil {
		return nil, err
	}
	if backend.GetLLM() == nil {
		return nil, errors.New("the selected backend has no model client")
	}
	return backendHandle{backend: backend, params: backend.GetScaledParameters(0)}, nil
}

// leafRequest is everything needed to run and observe one leaf subagent
// request. buildLeafRequest is its single construction site; the outgoing
// request (tools, options, backend) must never be assembled inline elsewhere,
// or the construction-level parity guarantees stop holding.
type leafRequest struct {
	Tools   []llms.Tool
	Options []llms.CallOption
	Backend leafBackend
}

func buildLeafRequest(mode constructionMode, parent Parent, resolveBackend backendAccessor, excluded []string) (leafRequest, error) {
	tools := parent.Tools
	if mode == constructionIsolated {
		tools = slices.DeleteFunc(slices.Clone(tools), func(t llms.Tool) bool { return t.Function == nil || slices.Contains(excluded, t.Function.Name) })
	}
	backend, err := resolveBackend()
	if err != nil {
		return leafRequest{}, fmt.Errorf("failed to get AI backend: %w", err)
	}

	opts := []llms.CallOption{
		llms.WithTools(tools),

		llms.WithReturnThinking(mode == constructionIsolated || parent.ReplayReasoning),
		llms.WithThinkingMode(backend.GetThinkingMode()),
	}
	params := backend.sampling()
	opts = append(opts,
		llms.WithTemperature(params.Temperature),
		llms.WithTopP(params.TopP),
		llms.WithFrequencyPenalty(params.FrequencyPenalty),
		llms.WithPresencePenalty(params.PresencePenalty),
	)
	return leafRequest{Tools: tools, Options: opts, Backend: backend}, nil
}

// newLeafIdentity builds the archive-name identity for one leaf run.
func newLeafIdentity(chatID int64) string {
	return fmt.Sprintf("leaf_%d_%d", chatID, time.Now().UnixNano())
}

// leafCompactionEnabled reports whether the independent delegate-task leaf
// compaction switch is on.
func leafCompactionEnabled(appCfg *config.Config) bool {
	if appCfg == nil {
		return false
	}
	orchCfg := appCfg.GetOrchestratorConfig()
	return orchCfg != nil && orchCfg.Compaction.LeafEnabled
}

// leafCompactionSession returns a fresh adaptive compaction session for one
// enabled leaf run. The session uses the leaf's own backend, request tools,
// captured layout, identity and archive policy so compaction stays
// leaf-scoped.
func leafCompactionSession(appCfg *config.Config, backend leafBackend, chatID int64, tools []llms.Tool, log *logging.Logger, layout sessioncompact.Layout, replay bool) (*sessionrewrite.ApplicationSession, error) {
	if !leafCompactionEnabled(appCfg) {
		return nil, fmt.Errorf("leaf compaction is disabled")
	}
	orchCfg := appCfg.GetOrchestratorConfig()

	// The compaction reminder tells the leaf to read the archive back; if
	// the leaf has no file-read tool that instruction cannot be followed,
	// so say so up front. The archive still serves the user directly.
	if !hasFileReadTool(tools) {
		log.WithString("component", "delegatetask").
			Warn("leaf compaction is enabled but the leaf toolset has no file-read tool; the leaf cannot read compaction archives back")
	}

	pool := agentpool.GetManager().Pool()
	if pool == nil {
		return nil, fmt.Errorf("agent pool not initialized")
	}
	appSession, err := sessionrewrite.NewSession(sessionrewrite.SessionParams{
		Compaction:      orchCfg.Compaction,
		Registry:        core.GetBackendRegistry(),
		Pool:            pool,
		Running:         backend.CoreBackend(),
		BackendName:     backend.GetName(),
		ContextTokens:   backend.GetContextLength(),
		MaxTokensHint:   backend.GetMaxTokens(),
		Tools:           tools,
		ReplayReasoning: replay,
		Layout:          layout,
		Identity:        newLeafIdentity(chatID),
		ChatID:          chatID,
		Logger:          log,
		TaskTimeout:     sessionrewrite.AgentPoolTaskTimeout(appCfg),
	})
	if err != nil {
		return nil, fmt.Errorf("initialize leaf compaction: %w", err)
	}
	return appSession, nil
}

// hasFileReadTool reports whether any tool name matches a known file-read
// tool (substring match, so MCP-prefixed filesystem tools also qualify).
func hasFileReadTool(tools []llms.Tool) bool {
	for _, tool := range tools {
		if tool.Function == nil {
			continue
		}
		for _, reader := range knownFileReadTools {
			if strings.Contains(tool.Function.Name, reader) {
				return true
			}
		}
	}
	return false
}

// fallbackTimeout is used when no configuration is present or the
// configured value fails to parse. It matches the configuration default
// ("70m"); the 60m floor for valid-but-low values is enforced inside the
// config accessor, so this fallback is the only duplicated constant.
const fallbackTimeout = 70 * time.Minute

// knownFileReadTools lists tool names that give a leaf read-back access to
// a compaction archive. Duplicated from the orchestrator's list rather than
// exported across packages: it backs a heuristic warning, not a gate, and
// keeping the copy local avoids a new shared dependency for five strings.
var knownFileReadTools = []string{
	"head_file",
	"tail_file",
	"read_file_lines",
	"read_file",
	"read_multiple_files",
}

// Package-level configuration variables for the delegate_task tool.
var (
	// defaultSystemPrompt is the system instruction for subtask agents.
	// Used when no subagent_type is specified or agent is not found.
	defaultSystemPrompt = `You are a specialized autonomous AI sub-agent invoked by a main AI assistant.
Your goal is to execute the specific task described in your prompt using the tools available to you.
You DO NOT have access to the user or the main conversation history; you only know what is in the prompt.
- Focus strictly on completing the requested task.
- Use tools as necessary to gather data or perform actions.
- When finished, return a clear, comprehensive, and concise summary of your findings, actions, and any final data requested.
- Provide all necessary context in your response so the main assistant can use your output effectively.`

	// MaxIterations is the maximum number of tool-calling iterations for subtasks.
	maxIterations = 180
)

// delegateTaskTool implements a tool for creating and managing subagents.
type delegateTaskTool struct {
	bound     *boundExecutor
	getLoader func() *agents.AgentLoader
}

// NewDelegateTaskTool supplies the unbound registry declaration.
func NewDelegateTaskTool(_ toolSchemaProvider) *delegateTaskTool { return &delegateTaskTool{} }

// Name returns the tool name for LangChain integration.
func (t *delegateTaskTool) Name() string {
	return "delegate_task"
}

// Description returns the tool description for AI understanding. The
// excluded-tools sentence is derived from the exclusion list actually in
// effect, so the prose the model reads can never drift from the names
// actually excluded.
func (t *delegateTaskTool) Description() string {
	return `Delegate one focused task and wait for its result. Provide the objective, necessary context and expected output. Optionally select a specialized subagent_type.
By default the agent starts isolated. fork_context requests the current caller's submitted prefix, excluding this tool round. Missing history falls back to isolation. Orchestration forbids forks.
Children inherit only permitted tools. Further delegation depends on the configured depth limit. At the limit continue locally.`
}

// DelegateTaskInput defines the parameters for creating a subagent.
type DelegateTaskInput struct {
	// Prompt describes what the subagent should accomplish.
	Prompt string `json:"prompt"`

	// SubagentType specifies which agent definition to use (optional).
	// If empty, uses default hardcoded prompt.
	// If specified but not found, falls back to default with warning.
	SubagentType string `json:"subagent_type"`

	// ForkContext requests the caller's submitted prefix when available.
	ForkContext bool `json:"fork_context"`
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
func (t *delegateTaskTool) GetOpenAISchema() llms.Tool {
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
						"description": "The instruction for the subagent to execute",
					},
					"subagent_type": map[string]any{
						"type":        "string",
						"description": "Optional: Type of specialized agent to use (e.g., 'agent-critic', 'go-expert-developer'). If not specified, uses default behavior.",
					},
					"fork_context": map[string]any{
						"type":        "boolean",
						"description": "When true, request the live caller prefix if available. Default: false.",
					},
				},
				"required": []string{"prompt"},
			},
		},
	}
}

// ValidateParameters validates the input parameters for the delegate_task tool.
func (t *delegateTaskTool) ValidateParameters(params map[string]any) error {
	for key := range params {
		for _, name := range [...]string{"prompt", "subagent_type", "fork_context"} {
			if key != name && strings.EqualFold(key, name) {
				return fmt.Errorf("use the exact argument name %q for delegate_task", name)
			}
		}
	}
	if prompt, _ := params["prompt"].(string); strings.TrimSpace(prompt) == "" {
		return errors.New("prompt is required and must be a non-empty string")
	}
	if value, present := params["subagent_type"]; present {
		if _, ok := value.(string); !ok {
			return errors.New("subagent_type must be a string; correct it or omit it")
		}
	}
	if value, present := params["fork_context"]; present {
		if _, ok := value.(bool); !ok {
			return errors.New("fork_context must be a boolean; correct it or omit it")
		}
	}
	return nil
}

// HasRequestScopedState returns false as this tool does not maintain request-scoped state.
func (t *delegateTaskTool) HasRequestScopedState() bool {
	return false
}

// Call executes the subagent with the given prompt.
// It launches a lightweight agent via agentpool with filtered tools
// and returns the response or error as plain text.
func (t *delegateTaskTool) Call(ctx context.Context, input string) (string, error) {
	return t.call(ctx, "", input)
}

func (t *delegateTaskTool) call(ctx context.Context, callID, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	log := logging.GetLogger().WithString("tool", "delegate_task")

	// JSON v2 rejects duplicate object members before a value can be overwritten.
	var params map[string]any
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		log.WithString("error_category", lightweight.SafeErrorCategory(err)).Warn("failed to parse input")
		return "", wrapLeafError("invalid JSON input: the delegate_task arguments must be a JSON object with a non-empty prompt and no duplicate argument names", err)
	}

	if err := t.ValidateParameters(params); err != nil {
		log.WithString("error_category", lightweight.SafeErrorCategory(err)).Warn("invalid parameters")
		return "", err
	}

	if t.bound == nil || !t.bound.parent.allows("delegate_task") || t.bound.restricted == nil {
		return "", errors.New("delegate_task has no authorized caller; continue locally")
	}
	args := DelegateTaskInput{Prompt: params["prompt"].(string)}
	args.SubagentType, _ = params["subagent_type"].(string)
	args.ForkContext, _ = params["fork_context"].(bool)
	intercept := t.bound.parent.Intercept
	if intercept != nil && args.ForkContext {
		return "", fmt.Errorf("delegate_task call %s: fork_context is disabled during orchestration; resubmit without it", callID)
	}
	appCfg := config.GetConfig()
	if appCfg == nil {
		return "", errors.New("delegate_task configuration is unavailable; continue locally")
	}
	child, err := childContext(ctx, appCfg.DelegateTask.MaxDepth)
	if err != nil {
		return "", err
	}
	invoke := func() (string, error) {
		return t.execute(child, appCfg, args, log)
	}
	var result string
	if intercept != nil {
		result, err = intercept(callID, args, invoke)
	} else {
		result, err = invoke()
	}
	if err == nil {
		callResult = resultCompleted
	}
	return result, err
}

func (t *delegateTaskTool) execute(ctx context.Context, appCfg *config.Config, args DelegateTaskInput, log *logging.Logger) (string, error) {
	prompt, subagentType, forkContext := args.Prompt, args.SubagentType, args.ForkContext

	// The leaf timeout is read lazily here (never at package init) and
	// feeds BOTH deadline wraps: the tool cap below and the pool's
	// per-task timeout on the submitted task, so neither can bind below
	// the other.
	timeout := resolveTimeout(log)

	// 3. Determine system prompt and skills to load
	var systemPromptToUse string
	var skillsToLoad []string
	var agentContent string
	var modelPurpose models.ModelPurpose

	if subagentType != "" {
		// Try to load specified agent
		agent, err := t.getLoader().GetAgent(subagentType)
		if err != nil {
			// Log warning, fall back to default
			log.WithString("subagent_type", subagentType).
				WithString("error_category", lightweight.SafeErrorCategory(err)).
				Warn("agent not found, using default prompt")
			systemPromptToUse = defaultSystemPrompt
		} else {
			systemPromptToUse = agent.Content
			agentContent = agent.Content
			skillsToLoad = agent.Skills
			modelPurpose = agent.Model
			log.WithString("subagent_type", subagentType).
				WithInt("skillsCount", len(skillsToLoad)).
				Debug("loaded agent definition")
		}
	} else {
		// No subagent_type specified, use default
		systemPromptToUse = defaultSystemPrompt
	}

	// 4. Resolve the chat ID for the leaf identity and compaction archive naming
	chatID, _ := requeststate.GetChatIDFromContext(ctx)

	parent := t.bound.parent
	var history []llms.MessageContent
	var layout sessioncompact.Layout
	mode := constructionIsolated
	if forkContext && len(t.bound.history) > 0 {
		mode = constructionFork
		if parent.Backend == nil || parent.Backend.GetLLM() == nil {
			return "", errors.New("delegate_task cannot fork without a calling backend; retry with fork_context set to false")
		}
		result, err := ctxbuild.BuildFork(t.bound.history, ctxbuild.ForkOptions{Composition: t.bound.composition, AgentInstructions: agentContent, LoadedSkills: renderSkills(skillsToLoad), Prompt: prompt})
		if err != nil {
			return "", wrapLeafError("delegate_task cannot fork invalid caller history or boundaries; continue locally or request isolation", err)
		}
		history = result.Messages
		layout = forkLayout(result)
	} else {
		if forkContext {
			systemPromptToUse = fallbackSystemPrompt(agentContent)
		}
		mgr := ctxwiring.NewManager(nil, false, requeststate.ScopeSubagentLeaf, ctxbuild.WithIsolatedToolCatalog(parent.Catalog))
		history, layout = buildIsolatedContextWithLayout(mgr, systemPromptToUse, skillsToLoad, prompt)
	}
	if err := ctx.Err(); err != nil {
		return "", leafStoppedError(ctx, err)
	}

	resolveBackend := func() (leafBackend, error) { return isolatedBackend(subagentType, modelPurpose) }
	if mode == constructionFork {
		resolveBackend = func() (leafBackend, error) {
			return backendHandle{backend: parent.Backend, params: parent.Sampling}, nil
		}
	}
	scope, known := requeststate.ToolScopeFromContext(ctx)
	graphToolsAllowed := known && chatID != 0 && graphtools.DelegatedAllowed() && (scope == requeststate.ScopeMain || ((scope == requeststate.ScopeOrchestrator || scope == requeststate.ScopeSubagentLeaf) && requeststate.GraphToolsGrantFromContext(ctx)))
	excluded := slices.Clone(leafExcludedTools(graphToolsAllowed))
	if depth(ctx) < appCfg.DelegateTask.MaxDepth {
		excluded = slices.DeleteFunc(excluded, func(name string) bool { return name == "delegate_task" })
	}
	if mode == constructionFork {
		excluded = forkGuardExcludedTools(excluded)
	}
	excluded = append(excluded, t.bound.excluded...)
	if !known {
		excluded = append(excluded, "search_tools", "call_tool")
	}
	req, err := buildLeafRequest(mode, parent, resolveBackend, excluded)
	if err != nil {
		log.WithString("error_category", lightweight.SafeErrorCategory(err)).Error("failed to get backend")
		return "", wrapLeafError(
			"delegate_task could not prepare the subagent request; check the configured models and backend registry",
			err,
		)
	}

	// 7. Create lightweight agent. Session compaction is wired only when leaf
	// compaction is enabled in the configuration; when disabled the option is
	// omitted entirely, so the leaf loop runs without session compaction
	// state or preflight.
	agentLogger := log.WithString("component", "lightweight-agent")
	replay := mode == constructionIsolated || parent.ReplayReasoning
	leafExecutor := &execution{parent: Parent{Tools: req.Tools, Backend: req.Backend.CoreBackend(), Sampling: req.Backend.sampling(), ReplayReasoning: replay, Catalog: parent.Catalog, Intercept: parent.Intercept}, restricted: t.bound.restricted, excluded: excluded, identity: fmt.Sprintf("delegate_task chat %d", chatID)}
	agentOpts := []lightweight.Option{
		lightweight.WithMaxIterations(maxIterations),
		lightweight.WithLogger(agentLogger),
		// The leaf's own resolved backend capacity, so the leaf reports
		// its own utilization; fork and isolated paths share this
		// construction and both receive it.
		lightweight.WithContextCapacity(int64(req.Backend.GetContextLength())),
	}
	if leafCompactionEnabled(appCfg) {
		compactionSession, err := leafCompactionSession(
			appCfg,
			req.Backend,
			chatID,
			req.Tools,
			agentLogger,
			layout, replay,
		)
		if err != nil {
			log.WithString("error_category", lightweight.SafeErrorCategory(err)).Error("failed to initialize leaf compaction")
			return "", wrapLeafError(
				"delegate_task could not initialize session compaction for the subagent; check orchestrator.compaction and agent_pool configuration",
				err,
			)
		}
		agentOpts = append(agentOpts, lightweight.WithSessionCompactor(compactionSession.Session))
	}
	agent := lightweight.New(req.Backend.GetLLM(), leafExecutor, agentOpts...)

	// 8. Get agent pool from manager
	pool := agentpool.GetManager().Pool()
	if pool == nil {
		log.Error("agent pool not initialized")
		return "", fmt.Errorf("agent pool not initialized")
	}

	// 9. Create task (the pool-side per-task timeout carries the same
	// value as the tool cap above)
	task := buildAgentTask(agent, &history, req.Options, timeout)
	// 10. Submit to pool with configured timeout
	ctx = withLeafActor(toolsearch.InheritScope(ctx), subagentType)
	// Leaf spawn boundary: the subagent's own tool calls run on the leaf
	// surface, overwriting the scope of whichever surface dispatched it.
	ctx = requeststate.WithToolScope(ctx, requeststate.ScopeSubagentLeaf)
	// The graph-tools grant follows the scope stamp on purpose: stamping a
	// scope withdraws any earlier grant, so a grant issued first would be
	// silently lost.
	if graphToolsAllowed {
		ctx = requeststate.WithGraphToolsGrant(ctx)
	}
	ctx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()

	result, err := pool.SubmitSync(ctx, task)
	// Observe subagent wall-clock on every return path from here: both the
	// err early return below and the success tail fire this defer, so a
	// future added early return cannot accidentally skip the observation.
	agentNameLabel := cmp.Or(subagentType, "general_purpose")
	backendName := req.Backend.GetName()
	if backendName == "" {
		backendName = "unknown"
		logging.GetLogger().
			WithString("component", "metrics").
			WithString("metric", "subagent_duration_seconds").
			Warn("backend name is empty; using \"unknown\" for the metric label")
	}
	defer observeSubagentDuration(result, backendName, agentNameLabel)
	// SubmitSync returns the task's execution error both as result.Error and
	// as err, so classify execution failures before submission failures.
	// Only caller cancellation/deadline or the agent's own stop sentinel is a
	// stop; a provider timeout that wraps context.DeadlineExceeded while the
	// caller context is live remains an execution failure.
	if result != nil && result.Error != nil {
		if leafStopped(ctx, result.Error) {
			log.WithString("error_category", lightweight.SafeErrorCategory(result.Error)).Warn("subagent stopped")
			return "", leafStoppedError(ctx, result.Error)
		}
		log.WithString("error_category", lightweight.SafeErrorCategory(result.Error)).Error("subagent execution failed")
		return "", leafExecutionError(result.Error)
	}
	if err != nil {
		if leafStopped(ctx, err) {
			log.WithString("error_category", lightweight.SafeErrorCategory(err)).Warn("subagent stopped")
			return "", leafStoppedError(ctx, err)
		}
		log.WithString("error_category", lightweight.SafeErrorCategory(err)).Error("pool submission failed")
		return "", wrapLeafError(
			"subagent submission failed: the agent pool could not accept the task; retry later or check pool capacity and application logs",
			err,
		)
	}

	// 12. Extract response content
	if len(result.Response.Choices) == 0 {
		log.Error("no response choices from subagent")
		return "", fmt.Errorf("no response from subagent")
	}

	response := result.Response.Choices[0].Content
	log.WithInt("response_length", len(response)).
		WithString("subagent_type", subagentType).
		Info("subagent completed successfully")

	return response, nil
}

// observeSubagentDuration records the subagent run wall-clock on the
// subagent_duration_seconds histogram. It is safe to call with a nil result
// or zero duration (both skip the observation). A panic inside the
// observation is recovered and logged so a metrics fault never breaks the
// tool result; the recover lives in this function, so it cannot mask panics
// from the caller.
//
// cron="false" is structural: the tool path is not the cron controller path.
// job_name="none" is the sentinel for a path that has no job name.
func observeSubagentDuration(result *agentpool.AgentResult, backendName, agentNameLabel string) {
	defer func() {
		if r := recover(); r != nil {
			logging.GetLogger().
				WithString("component", "metrics").
				WithString("metric", "subagent_duration_seconds").
				WithString("panic_type", fmt.Sprintf("%T", r)).
				Warn("observation panicked; swallowed")
		}
	}()
	// Skip nil result (submission error) and zero duration (would skew the
	// histogram toward zero).
	if result == nil || result.Duration <= 0 {
		return
	}
	metrics.SubagentDurationSeconds.
		WithLabelValues(backendName, agentNameLabel, "false", "none").
		Observe(result.Duration.Seconds())
}

func forkLayout(result *ctxbuild.ForkResult) sessioncompact.Layout {
	return sessioncompact.NewForkLayout(sessioncompact.ForkCounts{
		ProtectedStatic:       result.Composition.ProtectedStatic,
		ProtectedPinnedMemory: result.Composition.ProtectedPinnedMemory,
		EligiblePriorSummary:  result.Composition.EligiblePriorSummary,
		ProtectedExamples:     result.Composition.ProtectedExamples,
		EligibleInherited:     result.Composition.EligibleInherited,
		ProtectedTask:         result.ProtectedTask,
	})
}

func renderSkills(skillsToLoad []string) []string {
	var blocks []string
	log := logging.GetLogger().WithString("component", "delegatetask")
	for _, skillName := range skillsToLoad {
		skill, err := skills.GetLoader().GetSkill(skillName)
		if err != nil {
			log.WithString("skill", skillName).
				WithString("error_category", lightweight.SafeErrorCategory(err)).
				Warn("skill not found for agent, skipping")
			continue
		}
		blocks = append(blocks, fmt.Sprintf("<loaded_skill name=\"%s\">\n%s\n</loaded_skill>", skillName, skill.Content))
	}
	return blocks
}

// leafStopped reports whether a leaf result or submission error represents a
// caller cancellation/deadline or the agent's own stop sentinel, rather than
// an infrastructure failure. A backend-originated context.DeadlineExceeded
// alone does not qualify while the caller context remains live.
func leafStopped(ctx context.Context, err error) bool {
	return ctx.Err() != nil || errors.Is(err, lightweight.ErrContextCancelled)
}

// leafWrappedError keeps the typed cause for errors.Is/errors.As while
// exposing only fixed safe text; provider and compaction errors may contain
// payloads that must not reach the tool response or logs.
type leafWrappedError struct {
	message string
	cause   error
}

func (e *leafWrappedError) Error() string {
	return e.message
}

func (e *leafWrappedError) Unwrap() error {
	return e.cause
}

func wrapLeafError(message string, cause error) error {
	return &leafWrappedError{message: message, cause: cause}
}

func leafStoppedError(ctx context.Context, err error) error {
	message := "subagent stopped: execution was canceled; no result was produced"
	if errors.Is(err, context.DeadlineExceeded) && ctx.Err() != nil && !errors.Is(ctx.Err(), context.Canceled) {
		message = "subagent stopped: the execution deadline expired; no result was produced"
	}
	return wrapLeafError(message, err)
}

func leafExecutionError(err error) error {
	var message string
	switch {
	case errors.Is(err, lightweight.ErrCompactionStorm):
		message = "subagent execution failed: compaction storm - repeated ineffective compaction aborted the session"
	case errors.Is(err, lightweight.ErrMandatoryBudgetExceeded):
		message = "subagent execution failed: mandatory session content exceeds the usable input budget after compaction; reduce the task or use a model with a larger context window"
	case errors.Is(err, lightweight.ErrCompactionStorageFailed):
		message = "subagent execution failed: session compaction could not publish required archive files; check orchestrator.compaction.archive_dir permissions and available disk space"
	case errors.Is(err, lightweight.ErrMaxIterationsExceeded):
		message = "subagent execution failed: iteration limit reached before completion; narrow the task or raise the configured limit"
	case errors.Is(err, context.DeadlineExceeded):
		message = "subagent execution failed: the model request timed out; retry or use a faster backend"
	default:
		message = "subagent execution failed: the model backend returned an error; retry or check the backend configuration and application logs"
	}
	return wrapLeafError(message, err)
}

// buildIsolatedContextWithLayout builds a standalone subagent context and
// captures its minimal construction layout in one place.
func buildIsolatedContextWithLayout(mgr ctxbuild.Manager, systemPrompt string, skillsToLoad []string, prompt string) ([]llms.MessageContent, sessioncompact.Layout) {
	history := buildIsolatedContext(mgr, systemPrompt, skillsToLoad, prompt)
	return history, sessioncompact.NewMinimalLayout(len(history))
}

// buildIsolatedContext builds a standalone subagent context with no repository
// access beyond Manager construction. The system prompt carries the agent (or
// default) prompt with each successfully loaded frontmatter skill body folded
// in, wrapped in the loaded-skill envelope. The skills reminder (skills
// location and available-skills listing) is emitted by BuildMinimal as a
// separate second system message from the Manager's wired reminder option, so
// that text exists in exactly one place.
func buildIsolatedContext(mgr ctxbuild.Manager, systemPrompt string, skillsToLoad []string, prompt string) []llms.MessageContent {
	var sb strings.Builder
	sb.WriteString(systemPrompt)
	for _, block := range renderSkills(skillsToLoad) {
		fmt.Fprintf(&sb, "\n\n%s", block)
	}
	return mgr.BuildMinimal(sb.String(), prompt)
}

// fallbackSystemPrompt picks the system prompt used when fork context building
// falls back to the isolated construction: the resolved agent content when an
// agent was loaded, otherwise the default subagent prompt.
func fallbackSystemPrompt(agentContent string) string {
	if agentContent != "" {
		return agentContent
	}
	return defaultSystemPrompt
}
