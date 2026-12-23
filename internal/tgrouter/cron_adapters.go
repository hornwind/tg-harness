package tgrouter

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/tasktool"
	"github.com/hornwind/tg-harness/internal/cron"
	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// =============================================================================
// Scheduler Repository Adapter
// =============================================================================

// cronSchedulerRepoAdapter adapts models.Repository to cron.RunRepository interface.
// The scheduler creates runs with ChatID set, and this adapter routes to the correct
// run bucket for each operation.
type cronSchedulerRepoAdapter struct {
	repo models.Repository
}

func newCronSchedulerRepoAdapter(repo models.Repository) *cronSchedulerRepoAdapter {
	return &cronSchedulerRepoAdapter{repo: repo}
}

// getBucketForChatID returns the run bucket for the given chat ID.
// Chat IDs are stored as direct bucket names (e.g., "123456", not "chat_123456").
func (a *cronSchedulerRepoAdapter) getBucketForChatID(chatID int64) (models.RunBucket, error) {
	bucketName := fmt.Sprintf("%d", chatID)
	return a.repo.GetRunBucket(bucketName)
}

// CreateRun creates a new run in the appropriate chat bucket.
func (a *cronSchedulerRepoAdapter) CreateRun(run *cron.Run) error {
	bucket, err := a.getBucketForChatID(run.ChatID)
	if err != nil {
		return fmt.Errorf("failed to get bucket for chat %d: %w", run.ChatID, err)
	}
	return bucket.CreateRun(run)
}

// =============================================================================
// Backend Registry Adapter
// =============================================================================

// cronBackendRegistryAdapter adapts core.BackendRegistry to cron.BackendRegistry interface.
type cronBackendRegistryAdapter struct {
	registry *core.BackendRegistry
}

func newCronBackendRegistryAdapter(registry *core.BackendRegistry) *cronBackendRegistryAdapter {
	return &cronBackendRegistryAdapter{registry: registry}
}

// GetBackend retrieves a backend by name and wraps it in an adapter.
func (a *cronBackendRegistryAdapter) GetBackend(name string) (cron.LLMBackend, error) {
	backend, err := a.registry.GetBackend(name)
	if err != nil {
		return nil, err
	}
	return &cronLLMBackendAdapter{backend: backend}, nil
}

// CoreRegistry returns the wrapped application backend registry for summary
// routing and automatic default alias resolution.
func (a *cronBackendRegistryAdapter) CoreRegistry() *core.BackendRegistry {
	return a.registry
}

// cronLLMBackendAdapter adapts core.Backend to cron.LLMBackend interface.
type cronLLMBackendAdapter struct {
	backend *core.Backend
}

// GetLLM returns the underlying LLM wrapped in an adapter.
func (a *cronLLMBackendAdapter) GetLLM() cron.LLM {
	return &cronLLMAdapter{llm: a.backend.GetLLM()}
}

// GetThinkingMode returns the wrapped backend's configured thinking mode.
func (a *cronLLMBackendAdapter) ChatOrigin() messagestorage.Origin { return a.backend.ChatOrigin() }

func (a *cronLLMBackendAdapter) GetThinkingMode() llms.ThinkingMode {
	return a.backend.GetThinkingMode()
}

// ContextLength returns the wrapped backend's context length so cron-built
// agents can compute their own utilization.
func (a *cronLLMBackendAdapter) ContextLength() int {
	return a.backend.GetContextLength()
}

// GetName returns the wrapped backend's registry name.
func (a *cronLLMBackendAdapter) GetName() string {
	return a.backend.GetName()
}

// GetMaxTokens returns the wrapped backend's maximum-token planning hint.
func (a *cronLLMBackendAdapter) GetMaxTokens() int {
	return a.backend.GetMaxTokens()
}

// CoreBackend returns the wrapped registry backend for summary routing.
func (a *cronLLMBackendAdapter) CoreBackend() *core.Backend {
	return a.backend
}

// cronLLMAdapter adapts openai.LLM to cron.LLM interface.
type cronLLMAdapter struct {
	llm interface {
		GenerateContent(ctx context.Context, messages []llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error)
		Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error)
	}
}

// GenerateContent generates a response from the LLM.
func (a *cronLLMAdapter) GenerateContent(ctx context.Context, messages []llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	return a.llm.GenerateContent(ctx, messages, opts...)
}

// Call generates a response from a simple prompt.
func (a *cronLLMAdapter) Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error) {
	return a.llm.Call(ctx, prompt, opts...)
}

// =============================================================================
// Tool Executor Adapter
// =============================================================================

// cronToolExecutorAdapter adapts tools.ToolExecutor to cron.ToolExecutor interface.
type cronToolExecutorAdapter struct {
	executor *tools.ToolExecutor
}

func newCronToolExecutorAdapter(executor *tools.ToolExecutor) *cronToolExecutorAdapter {
	return &cronToolExecutorAdapter{executor: executor}
}

// cronSchemaExcludedTools hides the shared chat task list from cron agent
// prompts. The cron controller's execution guard is deliberately NOT
// extended with these names: that list is shared with isolated
// delegate_task leafs, which must keep the task tools.
var cronSchemaExcludedTools = tasktool.ToolNames

// cronSchemaExcludeAll composes every schema-side exclusion the cron wire
// applies: the task tools above plus the shared subagent list, which carries
// the main-conversation-only tools. Both adapter schema paths filter with
// this one composed set, so neither path can serve a name the other
// withholds; a caller passing the subagent list alone must not re-expose
// the task tools.
func cronSchemaExcludeAll(extra ...string) []string {
	return slices.Concat(cronSchemaExcludedTools, lightweight.SubagentExcludedTools, extra)
}

// GetToolSchemas returns the tool schemas visible to cron agents.
func (a *cronToolExecutorAdapter) GetToolSchemas() []llms.Tool {
	return a.executor.GetFilteredToolSchemas(cronSchemaExcludeAll()...)
}

// GetFilteredToolSchemas applies the cron-side composed exclusions on top of
// the caller's own, so names withheld from the cron surface stay hidden
// regardless of what the caller passes.
func (a *cronToolExecutorAdapter) GetFilteredToolSchemas(excludeTools ...string) []llms.Tool {
	return a.executor.GetFilteredToolSchemas(cronSchemaExcludeAll(excludeTools...)...)
}

// ProcessToolCall executes a tool call and returns the result.
func (a *cronToolExecutorAdapter) ProcessToolCall(ctx context.Context, toolCall llms.ToolCall) (any, error) {
	return a.executor.ProcessToolCall(ctx, toolCall)
}

// =============================================================================
// Agent Executor Adapter
// =============================================================================

// cronAgentExecutorAdapter adapts pkg/agentpool to cron.AgentExecutor interface.
type cronAgentExecutorAdapter struct {
	pool *agentpool.AgentPool
}

func newCronAgentExecutorAdapter() *cronAgentExecutorAdapter {
	return &cronAgentExecutorAdapter{
		pool: agentpool.GetManager().Pool(),
	}
}

func (a *cronAgentExecutorAdapter) Submit(ctx context.Context, task *cron.AgentTask) error {
	// Convert cron.AgentTask to agentpool.AgentTask
	poolTask := &agentpool.AgentTask{
		ID:         task.ID,
		Agent:      task.Agent,
		History:    task.History,
		LLMOptions: task.LLMOptions,

		OnComplete: func(result *agentpool.AgentResult) {
			if task.OnComplete != nil {
				cronResult := &cron.AgentResult{
					TaskID:   result.TaskID,
					Response: result.Response,
					Error:    result.Error,
					Duration: result.Duration,
				}
				task.OnComplete(cronResult)
			}
		},
	}
	return mapCronPoolError(a.pool.Submit(ctx, poolTask))
}

// Pool returns the shared pool used to execute cron tasks and summaries.
func (a *cronAgentExecutorAdapter) Pool() *agentpool.AgentPool {
	return a.pool
}

// mapCronPoolError translates pool sentinels to the cron interface's local
// sentinels so controller error classification works in production.
func mapCronPoolError(err error) error {
	switch {
	case err == nil:
		return nil
	case errors.Is(err, agentpool.ErrPoolFull):
		return cron.ErrAgentPoolFull
	case errors.Is(err, agentpool.ErrPoolStopped):
		return cron.ErrAgentPoolStopped
	case errors.Is(err, agentpool.ErrInvalidTask):
		return cron.ErrInvalidAgentTask
	default:
		return err
	}
}

// =============================================================================
// Dreaming Handler Adapter
// =============================================================================

// cronDreamingHandlerAdapter adapts a DreamingHandler implementation to the
// cron-side dreaming dispatch interface. The wrapped handler is injected by
// the caller so the router wiring site alone decides what backs dreaming
// dispatch, mirroring how the other cron adapters keep construction at the
// wiring.
type cronDreamingHandlerAdapter struct {
	handler cron.DreamingHandler
}

func newCronDreamingHandlerAdapter(handler cron.DreamingHandler) *cronDreamingHandlerAdapter {
	return &cronDreamingHandlerAdapter{handler: handler}
}

func (a *cronDreamingHandlerAdapter) RunDreaming(ctx context.Context, chatID int64, jobName string) models.RunStatus {
	return a.handler.RunDreaming(ctx, chatID, jobName)
}

// =============================================================================
// Response Sender Adapter
// =============================================================================

// cronResponseSenderAdapter adapts QueueIntegration to cron.ResponseSender interface.
type cronResponseSenderAdapter struct {
	qi *QueueIntegration
}

func newCronResponseSenderAdapter(qi *QueueIntegration) *cronResponseSenderAdapter {
	return &cronResponseSenderAdapter{qi: qi}
}

func (a *cronResponseSenderAdapter) SendResponse(chatID int64, message string, msgType models.MsgType) error {
	carriage := &models.Carriage{
		ChatID:  chatID,
		MsgType: msgType,
		Msg: &models.Message{
			Username:  "internal_cron_agent",
			Role:      "user",
			Text:      message,
			Timestamp: time.Now().Format(time.RFC1123Z),
		},
	}
	return a.qi.SendMessageToQueue(context.Background(), carriage)
}

// =============================================================================
// Prompt Submitter Adapter
// =============================================================================

// cronPromptSubmitterAdapter adapts QueueIntegration to cron.PromptSubmitter interface.
type cronPromptSubmitterAdapter struct {
	qi *QueueIntegration
}

func newCronPromptSubmitterAdapter(qi *QueueIntegration) *cronPromptSubmitterAdapter {
	return &cronPromptSubmitterAdapter{qi: qi}
}

func (a *cronPromptSubmitterAdapter) SubmitPrompt(chatID int64, prompt string) error {
	carriage := &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeCron,
		Msg: &models.Message{
			Username:  "internal_cron_reminder",
			Role:      "user",
			Text:      prompt,
			Timestamp: time.Now().Format(time.RFC1123Z),
		},
	}
	return a.qi.SendMessageToQueue(context.Background(), carriage)
}

// =============================================================================
// Agent Resolver Adapter
// =============================================================================

// cronAgentResolverAdapter adapts agents.AgentLoader to cron.AgentResolver interface.
type cronAgentResolverAdapter struct {
	loader *agents.AgentLoader
}

// newCronAgentResolverAdapter binds the resolver to the given loader. A nil
// loader falls back to the process-global singleton; passing an explicit
// instance lets tests use an isolated loader instead.
func newCronAgentResolverAdapter(loader *agents.AgentLoader) *cronAgentResolverAdapter {
	if loader == nil {
		logging.GetLogger().
			WithString("component", "cron-adapter").
			Debug("agent loader not provided, defaulting to singleton")
		loader = agents.GetLoader()
	}
	return &cronAgentResolverAdapter{loader: loader}
}

func (a *cronAgentResolverAdapter) GetAgentContent(name string) (string, error) {
	agent, err := a.loader.GetAgent(name)
	if err != nil {
		return "", err
	}
	return agent.Content, nil
}

// GetAgentSkills returns the frontmatter skill names declared by the named agent.
func (a *cronAgentResolverAdapter) GetAgentSkills(name string) ([]string, error) {
	agent, err := a.loader.GetAgent(name)
	if err != nil {
		return nil, err
	}
	return agent.Skills, nil
}

func (a *cronAgentResolverAdapter) FormatAgentsMetadata() string {
	meta := a.loader.GetMeta()
	return agents.FormatAgentsMetadata(meta)
}
