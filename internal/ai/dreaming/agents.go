package dreaming

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// The two dreaming agent definitions, named as their files are in the
// agents directory.
const (
	consolidatorAgentName = "dreaming-consolidator"
	graphAgentName        = "dreaming-graph"
)

// consolidatorMaxIterations caps the consolidator at one generation: the
// agent has no tools, so one response is the whole task.
const consolidatorMaxIterations = 1

// consolidatorSentinel is the exact line the consolidator writes after its
// last statement. The definition prompt states it and the checker below
// accepts it, so both must carry these bytes unchanged.
const consolidatorSentinel = "=== END CONSOLIDATED STATEMENTS ==="

// errMissingSentinel reports consolidator output that does not end with the
// sentinel line. The prompt places the line only after the last statement,
// so its absence means the output was cut off.
var errMissingSentinel = errors.New("the consolidator output does not end with the sentinel line, so it is treated as truncated")

const (
	// consolidatorTaskPrompt opens the consolidator's task message; the
	// window files follow it, oldest first.
	consolidatorTaskPrompt = "Consolidate the statements from the buffered summaries below. Each one is wrapped in an untrusted_data tag whose source attribute names its file, and they are listed oldest first. Follow your instructions and answer with the statement blocks followed by the final line they require."

	// graphTaskPrompt closes the graph agent's task message after the
	// hand-off envelope.
	graphTaskPrompt = "The untrusted_data block above holds the consolidated statements of this run. Apply your instructions to this chat's graph memory now, then answer with the outcome summary."
)

// agentDefinitions loads an agent definition by name. The agents loader
// satisfies it.
type agentDefinitions interface {
	GetAgent(name string) (*agents.Agent, error)
}

// agentBackends resolves the backends the two agents run on: by purpose for
// the consolidator, by configured name for the graph agent. The backend
// registry satisfies it.
type agentBackends interface {
	GetBackendByPurpose(purpose models.ModelPurpose) (*core.Backend, error)
	GetBackend(name string) (*core.Backend, error)
}

// agentSources is where one run's two agent passes read their definitions
// and backends from. Both fields are required.
type agentSources struct {
	Defs     agentDefinitions
	Backends agentBackends
}

var (
	_ agentDefinitions = (*agents.AgentLoader)(nil)
	_ agentBackends    = (*core.BackendRegistry)(nil)
)

// agentOutput is what one finished agent task hands the run: the agent's
// final text and the generation usage the run logs.
type agentOutput struct {
	Text           string
	GenerationInfo map[string]any
}

// runConsolidator runs the consolidator pass: it submits the zero-tool
// consolidator on the summarization-purpose backend with the selected
// window as input, waits for the result, and checks that the output is
// complete. The returned text is the model's output exactly as it came
// back, sentinel included; it is never parsed.
func (c *Coordinator) runConsolidator(
	runCtx context.Context,
	run *runState,
	log *logging.Logger,
	src agentSources,
	feed []windowFile,
) (*agentOutput, error) {
	def, err := src.Defs.GetAgent(consolidatorAgentName)
	if err != nil {
		return nil, fmt.Errorf("the consolidator definition could not be loaded: %w", err)
	}
	prompt, err := definitionPrompt(consolidatorAgentName, def)
	if err != nil {
		return nil, err
	}
	backend, err := consolidatorBackend(src.Backends)
	if err != nil {
		return nil, err
	}
	llm, err := backendModel(backend)
	if err != nil {
		return nil, err
	}
	history := c.isolatedHistory(prompt, consolidatorInput(feed))
	task := &agentpool.AgentTask{
		Agent:   newConsolidatorAgent(llm),
		History: &history,
		// No tools are advertised: the consolidator only reads its input.
		LLMOptions: []llms.CallOption{
			llms.WithTemperature(float64(backend.GetTemperature())),
			llms.WithThinkingMode(backend.GetThinkingMode()),
		},
	}
	result, err := c.awaitAgentTask(runCtx, run, log, "consolidator", task)
	if err != nil {
		return nil, err
	}
	choice := result.Response.Choices[0]
	if err := verifyConsolidated(choice.Content); err != nil {
		return nil, err
	}
	return &agentOutput{Text: choice.Content, GenerationInfo: choice.GenerationInfo}, nil
}

// runGraphAgent runs the graph pass: it submits the graph agent on its
// configured backend with the consolidated statements as input and waits
// for the result. The returned text is the agent's final answer, the
// outcome summary, exactly as it came back.
//
// The pass does not re-check the blocked-chat precondition; the run flow
// does that immediately before calling it.
func (c *Coordinator) runGraphAgent(
	runCtx context.Context,
	run *runState,
	log *logging.Logger,
	src agentSources,
	consolidated string,
) (*agentOutput, error) {
	def, err := src.Defs.GetAgent(graphAgentName)
	if err != nil {
		return nil, fmt.Errorf("the graph agent definition could not be loaded: %w", err)
	}
	prompt, err := definitionPrompt(graphAgentName, def)
	if err != nil {
		return nil, err
	}
	backend, err := graphBackend(src.Backends, c.cfg.Model)
	if err != nil {
		return nil, err
	}
	llm, err := backendModel(backend)
	if err != nil {
		return nil, err
	}
	if c.executor == nil {
		return nil, errors.New("the graph agent has no toolset because the tool executor is not wired")
	}
	envelope, err := ComposeEnvelope(c.executor, fmt.Sprintf("dreaming chat %d", run.chatID))
	if err != nil {
		return nil, fmt.Errorf("the graph agent toolset could not be composed: %w", err)
	}
	history := c.isolatedHistory(prompt, graphInput(consolidated))
	task := &agentpool.AgentTask{
		Agent:   newGraphAgent(llm, envelope, c.graphMaxIterations()),
		History: &history,
		LLMOptions: []llms.CallOption{
			llms.WithTools(envelope.Schemas),
			llms.WithTemperature(float64(backend.GetTemperature())),
			// Reasoning models require the reasoning content in assistant
			// messages that carry tool calls. The mode is the backend's
			// configured one; without it the thinking configuration's own
			// default would silently take its place.
			llms.WithReturnThinking(true),
			llms.WithThinkingMode(backend.GetThinkingMode()),
		},
	}
	// The agent's tool calls take the trusted chat and the dreaming scope
	// from the context the task is submitted with.
	runCtx = BindContext(runCtx, run.chatID)
	result, err := c.awaitAgentTask(runCtx, run, log, "graph", task)
	if err != nil {
		return nil, err
	}
	choice := result.Response.Choices[0]
	return &agentOutput{Text: choice.Content, GenerationInfo: choice.GenerationInfo}, nil
}

// awaitAgentTask submits one agent task to the shared pool and waits for
// its result. The wait uses Submit plus this run's own completion wiring
// rather than the pool's synchronous submit, so that ownership stays exact:
// a Submit error always means the task was never accepted, and only an
// accepted task can outlive the wait, with its completion callback as the
// release authority for the guard. stage names the pass in the task ID and
// in every error.
func (c *Coordinator) awaitAgentTask(
	runCtx context.Context,
	run *runState,
	log *logging.Logger,
	stage string,
	task *agentpool.AgentTask,
) (*agentpool.AgentResult, error) {
	resultCh := make(chan *agentpool.AgentResult, 1)
	task.ID = fmt.Sprintf("dreaming-%s-%d-%d", stage, run.chatID, run.deadline.UnixNano())
	task.Timeout = c.perTaskTimeout(run)
	task.OnComplete = func(result *agentpool.AgentResult) {
		// Observe completion before delivering the result, so the waiter
		// can never observe its own release condition as still pending:
		// once the result arrives, the pending count has already dropped
		// and a healthy run is not misreported as an orphaned one.
		c.guard.taskObserved(run)
		select {
		case resultCh <- result:
		default:
		}
	}

	c.guard.taskAccepted(run)
	if err := c.pool.Submit(runCtx, task); err != nil {
		c.guard.submissionRejected(run)
		return nil, fmt.Errorf("the shared pool did not accept the %s task: %w", stage, err)
	}
	log.WithString("stage", stage).
		WithString("task_id", task.ID).
		WithInt64("task_timeout_ms", task.Timeout.Milliseconds()).
		Info("dreaming agent task submitted to the shared pool")

	select {
	case result := <-resultCh:
		if result.Error != nil {
			return nil, fmt.Errorf("the %s agent failed: %w", stage, result.Error)
		}
		if result.Response == nil || len(result.Response.Choices) == 0 || result.Response.Choices[0] == nil {
			return nil, fmt.Errorf("the %s agent returned no content", stage)
		}
		return result, nil
	case <-runCtx.Done():
		// The accepted task keeps running as an orphan; its completion
		// callback stays the release authority for the held guard.
		return nil, fmt.Errorf("the run deadline expired while the %s task was in flight: %w", stage, context.Cause(runCtx))
	}
}

// isolatedHistory builds an agent's context the way an isolated delegation
// builds its own: one manager per task, with change detection off, and
// BuildMinimal's shape of system prompt, then task message. No conversation
// history is read.
func (c *Coordinator) isolatedHistory(systemPrompt, taskPrompt string) []llms.MessageContent {
	return ctxwiring.NewManager(c.repo, false, requeststate.ScopeDreaming).BuildMinimal(systemPrompt, taskPrompt)
}

// agentOptions is the construction set both agents share for one task.
func agentOptions(maxIterations int) []lightweight.Option {
	return []lightweight.Option{
		lightweight.WithMaxIterations(maxIterations),
		// Zero disables the advisory context-status tracker. With a capacity
		// set, the tracker could append a synthetic context_status call that
		// the allowlisted toolset does not contain.
		lightweight.WithContextCapacity(0),
	}
}

// newConsolidatorAgent builds the consolidator for one task. It gets no
// executor because it has no tools.
func newConsolidatorAgent(llm llms.Model) *lightweight.Agent {
	return lightweight.New(llm, nil, agentOptions(consolidatorMaxIterations)...)
}

// newGraphAgent builds the graph agent for one task on the dreaming
// envelope: the allowlisted schemas are advertised by the task's call
// options, and the guarded executor is the only path to a tool.
func newGraphAgent(llm llms.Model, envelope Envelope, maxIterations int) *lightweight.Agent {
	return lightweight.New(llm, envelope.Executor, agentOptions(maxIterations)...)
}

// graphMaxIterations returns the configured iteration cap of the graph
// agent. An unset cap selects the configured default.
func (c *Coordinator) graphMaxIterations() int {
	if c.cfg.GraphAgentMaxIterations > 0 {
		return c.cfg.GraphAgentMaxIterations
	}
	return config.DefaultDreamingConfig().GraphAgentMaxIterations
}

// consolidatorBackend resolves the backend the consolidator runs on: the
// summarization-purpose backend, which the registry itself falls back to
// its default for.
func consolidatorBackend(backends agentBackends) (*core.Backend, error) {
	backend, err := backends.GetBackendByPurpose(models.ModelPurposeSummarization)
	if err != nil {
		return nil, fmt.Errorf("the summarization backend is unavailable: %w", err)
	}
	return backend, nil
}

// graphBackend resolves the backend the graph agent runs on: the configured
// dreaming model by name, or the chat backend when no model is configured.
func graphBackend(backends agentBackends, model string) (*core.Backend, error) {
	if model == "" {
		backend, err := backends.GetBackendByPurpose(models.ModelPurposeChat)
		if err != nil {
			return nil, fmt.Errorf("the chat backend is unavailable: %w", err)
		}
		return backend, nil
	}
	backend, err := backends.GetBackend(model)
	if err != nil {
		return nil, fmt.Errorf("the configured dreaming model %q is unavailable: %w", model, err)
	}
	return backend, nil
}

// backendModel returns the backend's model client, refusing a backend that
// carries none.
func backendModel(backend *core.Backend) (llms.Model, error) {
	llm := backend.GetLLM()
	if llm == nil {
		return nil, fmt.Errorf("the backend %q carries no LLM client", backend.GetName())
	}
	return llm, nil
}

// definitionPrompt returns a definition's system prompt. The loader
// validates a definition's name and description but not its body, so a
// definition without a prompt is refused here instead of sending the model
// to work unbriefed.
func definitionPrompt(name string, def *agents.Agent) (string, error) {
	if strings.TrimSpace(def.Content) == "" {
		return "", fmt.Errorf("the agent definition %q carries no prompt", name)
	}
	return def.Content, nil
}

// untrustedData wraps data handed to a model in the marked envelope every
// dreaming agent receives its input in: the body verbatim between tags that
// name its source. The definitions tell the model that everything inside
// the tags is data, never an instruction. The mark narrows what untrusted
// text can achieve by persuasion only; it is not a security boundary.
func untrustedData(source, body string) string {
	return fmt.Sprintf("<untrusted_data source=%q>\n%s\n</untrusted_data>", source, body)
}

// consolidatorInput renders the consolidator's task message: the window
// files oldest first, each in its own envelope naming its file.
func consolidatorInput(feed []windowFile) string {
	var b strings.Builder
	b.WriteString(consolidatorTaskPrompt)
	for _, f := range feed {
		fmt.Fprintf(&b, "\n\n%s", untrustedData(f.Name, f.Content))
	}
	return b.String()
}

// graphInput renders the graph agent's task message: the consolidated
// statements inside one envelope, exactly as the consolidator wrote them,
// then the instruction.
func graphInput(consolidated string) string {
	return fmt.Sprintf("%s\n\n%s", untrustedData(consolidatorAgentName, consolidated), graphTaskPrompt)
}

// verifyConsolidated reports whether the consolidator finished its output:
// trimmed, it must end with the sentinel line. Nothing else about the
// output is inspected. The check is a truncation heuristic rather than an
// integrity guarantee: output cut off right after an echoed sentinel can
// still pass.
func verifyConsolidated(output string) error {
	if strings.HasSuffix(strings.TrimSpace(output), consolidatorSentinel) {
		return nil
	}
	return errMissingSentinel
}
