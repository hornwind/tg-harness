package dreaming

import (
	"context"
	"fmt"
	"strconv"
	"strings"

	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// tailAgentMaxIterations caps the tail summarization agent at a single
// generation: the agent is constructed without tools, so one response is
// the whole task.
const tailAgentMaxIterations = 1

// fallbackTailSummarizationPrompt is the dreaming tail prompt used when
// the configured contextCompactionPrompt is empty. It follows the
// compaction summary's purpose — a factual digest of the conversation —
// because the dreaming pass consumes the result as buffered graph input,
// not as live chat context.
const fallbackTailSummarizationPrompt = `Summarize the conversation tail below for a nightly memory-maintenance pass.
Write a compact factual digest in English.
Preserve every distinct fact, who stated it, and any explicit time information.
Distinguish forwarded content from the sender's own statements, retaining the original source and publication date when relevant. Forwarding alone does not establish authorship, agreement, or endorsement.
Keep chronology and do not resolve contradictions: carry disagreeing statements side by side.
Omit greetings, small talk, and formatting chatter.
Output only the summary text.`

// readLiveTail reads the chat's uncompacted live tail: the active nested
// bucket's rows since the last compaction switch. The bucket name is the
// exact canonical chat ID, and the active bucket is both resolved and
// iterated inside ONE bbolt View transaction, so the returned rows are a
// consistent snapshot that cannot interleave with a compaction's bucket
// switch. Opening the bucket may idempotently initialize bucket
// structure. Raw archives are never read and the live compacted_context
// key is never read, modified, or deleted. A chat with no messages
// yields an empty tail, not an error.
func readLiveTail(repo models.Repository, chatID int64) ([]*models.Message, error) {
	ctxBucket, err := bboltstor.GetContextBucket(repo, strconv.FormatInt(chatID, 10))
	if err != nil {
		return nil, fmt.Errorf("dreaming tail read could not open the context bucket for chat %d: %w", chatID, err)
	}
	messages, err := ctxBucket.GetCurrentContext("")
	if err != nil {
		return nil, fmt.Errorf("dreaming tail read could not read the active context bucket for chat %d: %w", chatID, err)
	}
	return messages, nil
}

// renderTail renders the tail messages with the protected summarization
// renderer, the same renderer the compaction summarization path uses.
func renderTail(messages []*models.Message) (string, error) {
	rows := make([]models.Message, len(messages))
	for i, msg := range messages {
		if msg == nil {
			return "", fmt.Errorf("nil dreaming tail row: %w", messagestorage.ErrInvalidRecord)
		}
		rows[i] = *msg
	}
	if _, err := messagestorage.ValidateAndAdjustSplit(rows, len(rows)); err != nil {
		return "", fmt.Errorf("invalid dreaming tail groups: %w", err)
	}
	var builder strings.Builder
	for _, msg := range messages {
		text, err := messagestorage.VisibleText(*msg)
		if err != nil {
			return "", fmt.Errorf("dreaming tail projection: %w", err)
		}
		visible := *msg
		visible.Text = text
		builder.WriteString(visible.StringForSummarization())
	}
	return builder.String(), nil
}

// tailPrompt returns the configured compaction summarization prompt when
// one is set, else the fallback dreaming tail prompt. A config-load
// warning already fires for the empty case; the fallback keeps the run
// honest instead of sending the model an empty instruction.
func tailPrompt() string {
	if cfg := config.GetConfig(); cfg != nil && cfg.ContextCompactionPrompt != "" {
		return cfg.ContextCompactionPrompt
	}
	return fallbackTailSummarizationPrompt
}

// summarizeTail runs the pooled zero-tool summarization agent over the
// uncompacted tail and waits for its result. The agent is a concrete
// lightweight agent on the summarization-purpose backend, built per task
// with a single-generation iteration cap and the advisory context-status
// tracker disabled.
//
// The wait uses Submit plus this run's own completion wiring rather than
// the pool's synchronous submit, because the synchronous helper folds
// rejection and deadline abandonment into one error return. Keeping them
// apart is what makes the ownership accounting exact: a Submit error
// always means the task was never accepted (its callback will never
// fire), and only a successful Submit can leave a task whose callback
// releases the guard after the run flow has already given up waiting.
func (c *Coordinator) summarizeTail(
	runCtx context.Context,
	run *runState,
	messages []*models.Message,
	log *logging.Logger,
) (string, error) {
	backend, err := c.registry.GetBackendByPurpose(models.ModelPurposeSummarization)
	if err != nil {
		return "", fmt.Errorf("the summarization backend is unavailable: %w", err)
	}
	llm := backend.GetLLM()
	if llm == nil {
		return "", fmt.Errorf("the summarization backend %q carries no LLM client", backend.GetName())
	}
	ag := lightweight.New(llm, nil,
		lightweight.WithMaxIterations(tailAgentMaxIterations),
		// Zero disables the advisory context-status tracker and its
		// synthetic status injection; no tools are advertised anyway.
		lightweight.WithContextCapacity(0),
	)
	tail, err := renderTail(messages)
	if err != nil {
		return "", err
	}
	history := lightweight.BuildHistory(tailPrompt(), tail, nil)
	resultCh := make(chan *agentpool.AgentResult, 1)
	task := &agentpool.AgentTask{
		ID:      fmt.Sprintf("dreaming-tail-%d-%d", run.chatID, run.deadline.UnixNano()),
		Agent:   ag,
		History: &history,
		LLMOptions: []llms.CallOption{
			llms.WithTemperature(float64(backend.GetTemperature())),
			llms.WithThinkingMode(backend.GetThinkingMode()),
		},
		Timeout: c.perTaskTimeout(run),
		OnComplete: func(result *agentpool.AgentResult) {
			// Observe completion before delivering the result, so the
			// waiter can never observe its own release condition as still
			// pending: once the result arrives, the pending count has
			// already dropped and a healthy run is not misreported as an
			// orphaned one.
			c.guard.taskObserved(run)
			select {
			case resultCh <- result:
			default:
			}
		},
	}

	c.guard.taskAccepted(run)
	if err := c.pool.Submit(runCtx, task); err != nil {
		c.guard.submissionRejected(run)
		return "", fmt.Errorf("the shared pool did not accept the tail summarization task: %w", err)
	}
	log.WithString("task_id", task.ID).
		WithInt("tail_messages", len(messages)).
		WithInt64("task_timeout_ms", task.Timeout.Milliseconds()).
		Info("dreaming tail summarization task submitted to the shared pool")

	select {
	case result := <-resultCh:
		if result.Error != nil {
			return "", fmt.Errorf("the tail summarization agent failed: %w", result.Error)
		}
		if result.Response == nil || len(result.Response.Choices) == 0 || result.Response.Choices[0] == nil {
			return "", fmt.Errorf("the tail summarization agent returned no content")
		}
		logUsage(log, stageTail, result.Response.Choices[0].GenerationInfo)
		return result.Response.Choices[0].Content, nil
	case <-runCtx.Done():
		// The accepted task keeps running as an orphan; its completion
		// callback stays the release authority for the held guard.
		return "", fmt.Errorf("the run deadline expired while the tail summarization task was in flight: %w", context.Cause(runCtx))
	}
}
