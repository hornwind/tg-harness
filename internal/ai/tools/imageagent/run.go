package imageagent

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/tools/imagegeneration"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	llms "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
)

// runTimeout bounds reference preparation and every agent pass of one run.
// It is a variable so tests can exercise deadline expiry deterministically.
var runTimeout = 20 * time.Minute

const (
	maxAttempts                = 3
	maxAgentIterations         = 10
	thinkingBudgetTokens       = 8000
	imagePartDetail            = "auto"
	agentGenerationToolName    = "image_generation_tool"
	sequentialThinkingToolName = "sequentialthinking"
	contextStatusToolName      = "context_status"
)

const (
	failureReferencePreparation = "reference-preparation-failure"
	failureAttemptBudget        = "attempt-budget-exhausted"
	failureRuntime              = "runtime-failure"
	failurePassSubmission       = "pass-submission-failure"
)

const (
	refusalAcceptedText = "image_generation_tool has already accepted this request; do not call it again; stop and reply with a short confirmation that the images are being generated and will be delivered automatically"
	refusalBudgetText   = "image_generation_tool cannot be called again because the image generation attempt budget is exhausted; stop and reply with a short note that the image could not be generated"
)

// runState owns one background image-agent run. The preparation goroutine
// initializes it and submits the first pass; the guarded executor mutates the
// ledger during a pass; the completion callback owns every transition after a
// pass.
type runState struct {
	chatID         int64
	runRequestID   string
	prompt         string
	references     []referenceSpec
	backend        VisionBackend
	lease          *imagegeneration.GateLease
	raw            RawGenerator
	pool           TaskSubmitter
	queues         imagegeneration.ChatQueueSource
	promptResolver PromptResolver
	fetchUserAgent string
	fetchTimeout   time.Duration
	sequential     agentTool
	contextStatus  agentTool
	ctx            context.Context
	cancel         context.CancelFunc
	started        time.Time

	agent   *lightweight.Agent
	history *[]llms.MessageContent
	llmOpts []llms.CallOption

	ledger        runLedger
	terminal      atomic.Bool
	leaseReleased atomic.Bool
}

// runLedger is the shared budget and acceptance record. accepted is set
// atomically from the raw tool's transfer critical section; the other fields
// are mutated only by the executor during a pass and by the callback after it.
type runLedger struct {
	mu          sync.Mutex
	attempts    int
	exhausted   bool
	lastFailure string
	accepted    atomic.Bool
}

func (l *runLedger) markAccepted() { l.accepted.Store(true) }

func (l *runLedger) isAccepted() bool { return l.accepted.Load() }

func (l *runLedger) incrementAttempts() {
	l.mu.Lock()
	l.attempts++
	l.mu.Unlock()
}

func (l *runLedger) attemptsUsed() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.attempts
}

func (l *runLedger) isExhausted() bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.exhausted
}

func (l *runLedger) lastFailureText() string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.lastFailure
}

// recordGenerationError consumes one attempt for an immediate generation error
// while attempts remain, or marks the budget exhausted when the third attempt
// has already been spent.
func (l *runLedger) recordGenerationError(text string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.lastFailure = text
	if l.exhausted {
		return
	}
	if l.attempts < maxAttempts {
		l.attempts++
		if l.attempts >= maxAttempts {
			l.exhausted = true
		}
		return
	}
	l.exhausted = true
}

func (t *ImageGenerationTool) newRun(
	ctx context.Context,
	cancel context.CancelFunc,
	chatID int64,
	runRequestID string,
	req generationRequest,
	backend VisionBackend,
	lease *imagegeneration.GateLease,
) *runState {
	return &runState{
		chatID:         chatID,
		runRequestID:   runRequestID,
		prompt:         req.prompt,
		references:     req.references,
		backend:        backend,
		lease:          lease,
		raw:            t.raw,
		pool:           t.pool,
		queues:         t.queues,
		promptResolver: t.promptResolver,
		fetchUserAgent: t.fetchUserAgent,
		fetchTimeout:   t.fetchTimeout,
		sequential:     t.sequential,
		contextStatus:  t.contextStatus,
		ctx:            ctx,
		cancel:         cancel,
		started:        time.Now(),
	}
}

// execute prepares references, resolves the prompt, builds the agent, and
// submits the first pass. Its deferred recovery turns pre-submission panics
// into a single runtime-failure notice and lease release.
func (r *runState) execute() {
	submitted := false
	defer func() {
		if recovered := recover(); recovered != nil {
			r.handleRunPanic(recovered, submitted)
		}
	}()

	dataURLs, err := prepareReferences(r.ctx, r.references, r.fetchUserAgent, r.fetchTimeout)
	if err != nil {
		r.handlePreparationError(err)
		return
	}
	if deadlineErr := checkRunDeadline(r.ctx, "before starting the image agent"); deadlineErr != nil {
		r.finishFailure(failureRuntime, "deadline", deadlineErr.Error(), 0)
		return
	}

	systemPrompt := resolveSystemPrompt(r.promptResolver, r.logContext())
	history := buildInitialHistory(systemPrompt, r.prompt, dataURLs)
	r.history = &history

	llm := r.backend.GetLLM()
	if llm == nil {
		r.finishFailure(failureRuntime, "configuration", "the vision backend has no LLM configured; register a vision-purpose backend with a valid model and retry", 0)
		return
	}
	executor := &guardedExecutor{run: r}
	r.agent = lightweight.New(
		llm,
		executor,
		lightweight.WithMaxIterations(maxAgentIterations),
		lightweight.WithContextCapacity(int64(r.backend.GetContextLength())),
		lightweight.WithLogger(newSubagentLogger()),
	)
	r.llmOpts = []llms.CallOption{
		llms.WithThinkingBudget(thinkingBudgetTokens),
		llms.WithReturnThinking(true),
		llms.WithThinkingMode(r.backend.GetThinkingMode()),
		llms.WithTools([]llms.Tool{
			r.raw.GetOpenAISchema(),
			r.sequential.GetOpenAISchema(),
			r.contextStatus.GetOpenAISchema(),
		}),
	}

	r.ledger.incrementAttempts()
	if err := r.submitPass(); err != nil {
		r.finishFailure(failurePassSubmission, "pass_submission", fmt.Sprintf("the image agent could not submit its first pass: %s", err.Error()), 0)
		return
	}
	submitted = true
}

func (r *runState) handlePreparationError(err error) {
	if errors.Is(err, errRunDeadline) {
		r.finishFailure(failureRuntime, "deadline", err.Error(), 0)
		return
	}
	if refErr, ok := errors.AsType[*referencePreparationError](err); ok {
		log := r.logContext().
			WithInt("reference_position", refErr.position).
			WithString("source_kind", refErr.sourceKind)
		if refErr.host != "" {
			log = log.WithString("host", refErr.host)
		}
		log.WithString("reason", truncateRunes(refErr.detail, imagegeneration.MaxNoticeDetailRunes)).
			Warn("image agent reference preparation failed")
		r.finishFailure(failureReferencePreparation, "reference_preparation", refErr.Error(), 0)
		return
	}
	r.finishFailure(failureReferencePreparation, "reference_preparation", err.Error(), 0)
}

func (r *runState) handleRunPanic(recovered any, submitted bool) {
	r.logContext().
		WithString("panic_type", fmt.Sprintf("%T", recovered)).
		Error("image agent run goroutine panicked")
	if submitted {
		// The completion callback owns the outcome once a pass was submitted.
		return
	}
	r.finishFailure(failureRuntime, "panic", "the image agent stopped unexpectedly; retry the request and check the application logs if it recurs", 0)
}

func (r *runState) submitPass() error {
	return r.pool.Submit(r.ctx, &agentpool.AgentTask{
		Agent:      r.agent,
		History:    r.history,
		LLMOptions: r.llmOpts,
		OnComplete: r.onPassComplete,
	})
}

func (r *runState) releaseLease() {
	if r.raw == nil || r.lease == nil {
		return
	}
	if !r.leaseReleased.CompareAndSwap(false, true) {
		return
	}
	r.raw.ReleaseGateLease(r.lease)
}

func (r *runState) cancelRun() {
	if r.cancel != nil {
		r.cancel()
	}
}

func (r *runState) logContext() *logging.Logger {
	return logging.GetLogger().WithString("component", "imageagent").
		WithInt64("chat_id", r.chatID).
		WithString("run_request_id", r.runRequestID)
}

func buildInitialHistory(systemPrompt, prompt string, dataURLs []string) []llms.MessageContent {
	parts := make([]llms.ContentPart, 0, len(dataURLs)+1)
	parts = append(parts, llms.TextContent{Text: prompt})
	for _, dataURL := range dataURLs {
		parts = append(parts, llms.ImageURLContent{Detail: imagePartDetail, URL: dataURL})
	}
	return lightweight.BuildHistoryWithParts(systemPrompt, parts, nil)
}

// guardedExecutor is the image agent's entire tool surface.
type guardedExecutor struct {
	run *runState
}

func (e *guardedExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	if tc.FunctionCall == nil {
		return nil, fmt.Errorf(
			"image agent received a tool call with no function; call one of %s, %s, or %s",
			agentGenerationToolName, sequentialThinkingToolName, contextStatusToolName,
		)
	}
	switch tc.FunctionCall.Name {
	case agentGenerationToolName:
		text, err := e.run.callGenerationTool(ctx, tc.FunctionCall.Arguments)
		if err != nil {
			return nil, err
		}
		return text, nil
	case sequentialThinkingToolName:
		text, err := e.run.sequential.Call(ctx, tc.FunctionCall.Arguments)
		if err != nil {
			return nil, err
		}
		return text, nil
	case contextStatusToolName:
		text, err := e.run.contextStatus.Call(ctx, tc.FunctionCall.Arguments)
		if err != nil {
			return nil, err
		}
		return text, nil
	default:
		return nil, fmt.Errorf(
			"image agent executor supports only the %s, %s, and %s tools; %q is not available in this run. Use one of the permitted tools or finish",
			agentGenerationToolName, sequentialThinkingToolName, contextStatusToolName, tc.FunctionCall.Name,
		)
	}
}

func (r *runState) callGenerationTool(ctx context.Context, args string) (string, error) {
	if r.ledger.isAccepted() {
		return "", errors.New(refusalAcceptedText)
	}
	if r.ledger.isExhausted() {
		return "", errors.New(refusalBudgetText)
	}
	message, callErr := r.raw.CallWithGateLease(ctx, r.lease, args, r.ledger.markAccepted)
	if r.ledger.isAccepted() {
		if callErr != nil || message == "" {
			return acceptanceMessage, nil //nolint:nilerr // acceptance is terminal; a late raw error cannot undo the transferred lease
		}
		return message, nil
	}
	if callErr != nil {
		r.ledger.recordGenerationError(sanitizeURLText(callErr.Error()))
		return "", callErr
	}
	return message, nil
}

// onPassComplete owns every outcome after a pass: success, budget/detail
// classification, nudge continuation, or one failure notice with a
// token-checked lease release. Unexpected panics still release the lease and
// cancel the run context; notice delivery is best-effort in that defect case.
func (r *runState) onPassComplete(result *agentpool.AgentResult) {
	continued := false
	defer func() {
		if recovered := recover(); recovered != nil {
			r.logContext().
				WithString("panic_type", fmt.Sprintf("%T", recovered)).
				Error("image agent completion callback panicked")
			if !continued {
				r.releaseLease()
			}
			r.cancelRun()
		}
	}()

	if r.terminal.Load() {
		r.logContext().Debug("ignoring image agent pass completion after a terminal outcome")
		return
	}

	if r.ledger.isAccepted() {
		r.finishSuccess()
		return
	}

	category := failureRuntime
	if r.ledger.isExhausted() || r.ledger.attemptsUsed() >= maxAttempts {
		category = failureAttemptBudget
	}
	if result == nil {
		r.finishFailure(category, "missing_result", "the image agent pass finished without a result; retry the request", 0)
		return
	}
	if result.Error != nil {
		errorCategory, detail, httpStatus := describePassError(result.Error)
		r.finishFailure(category, errorCategory, detail, httpStatus)
		return
	}
	if category == failureAttemptBudget {
		var detail string
		if r.ledger.lastFailureText() != "" {
			detail = "the image generation tool returned an error; review the image request and retry"
		}
		r.finishFailure(category, "attempt_budget_exhausted", detail, 0)
		return
	}

	r.ledger.incrementAttempts()
	nudge := buildNudgeMessage(r.ledger.lastFailureText())
	*r.history = append(*r.history, llms.TextParts(llms.ChatMessageTypeHuman, nudge))
	r.logContext().
		WithInt("attempts_used", r.ledger.attemptsUsed()).
		Info("image agent nudge appended")
	if err := r.submitPass(); err != nil {
		r.finishFailure(failurePassSubmission, "pass_submission", fmt.Sprintf("the image agent could not submit its next pass: %s", err.Error()), 0)
		return
	}
	continued = true
}

func (r *runState) finishSuccess() {
	if !r.terminal.CompareAndSwap(false, true) {
		return
	}
	defer r.cancelRun()
	r.logContext().
		WithInt("attempts_used", r.ledger.attemptsUsed()).
		WithInt64("duration_ms", time.Since(r.started).Milliseconds()).
		Info("image agent run succeeded")
}

func describePassError(err error) (category, detail string, httpStatus int) {
	if errors.Is(err, context.DeadlineExceeded) {
		category = "timeout"
	} else {
		category = lightweight.SafeErrorCategory(err)
	}
	if statusErr, ok := errors.AsType[interface {
		error
		HTTPStatusCode() int
	}](err); ok {
		httpStatus = statusErr.HTTPStatusCode()
		switch httpStatus {
		case http.StatusUnauthorized, http.StatusForbidden:
			detail = "check the vision backend credentials and model access, then retry"
		case http.StatusTooManyRequests:
			detail = "the vision backend rate limit was reached; wait and retry"
		case http.StatusBadRequest, http.StatusRequestEntityTooLarge, http.StatusUnprocessableEntity:
			detail = "check that the vision model accepts the request and references, then retry"
		default:
			detail = "check the configured vision backend and retry"
		}
		return category, fmt.Sprintf("the vision model request failed (%s, HTTP %d); %s", category, httpStatus, detail), httpStatus
	}
	switch category {
	case "cancellation":
		detail = "the vision model request was canceled; retry the image request"
	case "timeout":
		detail = "the vision model request timed out; retry the image request"
	case "max_iterations":
		detail = "the image agent reached the maximum iterations; simplify the image request and retry"
	case "empty_response":
		detail = "the vision model returned an empty response; retry and check the configured vision backend if it recurs"
	default:
		detail = "the image agent could not complete its pass; check the configured vision backend and retry"
	}
	return category, fmt.Sprintf("(%s) %s", category, detail), 0
}

func (r *runState) finishFailure(category, errorCategory, detail string, httpStatus int) {
	if !r.terminal.CompareAndSwap(false, true) {
		return
	}
	defer r.cancelRun()
	defer r.releaseLease()

	sanitized := sanitizeURLText(strings.TrimSpace(detail))
	bounded := truncateRunes(sanitized, imagegeneration.MaxNoticeDetailRunes)
	log := r.logContext().
		WithInt("attempts_used", r.ledger.attemptsUsed()).
		WithString("failure_category", category).
		WithString("last_error_category", errorCategory).
		WithString("last_error_detail", bounded)
	if httpStatus != 0 {
		log = log.WithInt("http_status", httpStatus)
	}
	log.Error("image agent run failed")

	r.releaseLease()
	notice := buildFailureNotice(category, sanitized)
	if err := imagegeneration.EnqueueToolNotice(r.queues, r.chatID, notice); err != nil {
		r.logContext().
			WithString("failure_category", category).
			WithError(err).
			Warn("failed to enqueue image agent failure notice")
	}
}

func buildNudgeMessage(lastFailure string) string {
	const base = "Your task result must be a generated image, but image_generation_tool has not accepted a generation request yet. Call image_generation_tool now with the final prompt; do not reply with text only and do not ask the user questions."
	detail := strings.TrimSpace(sanitizeURLText(lastFailure))
	if detail == "" {
		return base
	}
	detail = truncateRunes(detail, imagegeneration.MaxNoticeDetailRunes)
	return fmt.Sprintf(
		"Your task result must be a generated image, but image_generation_tool has not accepted a generation request yet. The previous attempt failed: %s. Correct the arguments and call image_generation_tool now with the final prompt; do not reply with text only and do not ask the user questions.",
		detail,
	)
}

func buildFailureNotice(category, detail string) string {
	detail = strings.TrimSpace(sanitizeURLText(detail))
	boundedDetail := truncateRunes(detail, imagegeneration.MaxNoticeDetailRunes)
	heading := fmt.Sprintf("%s: image generation failed (%s).", imagegeneration.ImageGeneratorIdentity, category)
	body := ""
	switch category {
	case failureAttemptBudget:
		if boundedDetail != "" {
			body = fmt.Sprintf(" The image agent did not complete a successful %s call within its attempt budget. Last error: %s", agentGenerationToolName, boundedDetail)
		} else {
			body = fmt.Sprintf(" The image agent did not call %s before its attempt budget ran out. The result must be a generated image.", agentGenerationToolName)
		}
	case failureReferencePreparation:
		if boundedDetail != "" {
			body = fmt.Sprintf(" A reference image could not be prepared: %s", boundedDetail)
		} else {
			body = " A reference image could not be prepared."
		}
	default:
		if boundedDetail != "" {
			body = fmt.Sprintf(" %s", boundedDetail)
		}
	}
	notice := fmt.Sprintf("%s%s", heading, body)
	return truncateRunes(notice, imagegeneration.MaxNoticeRunes)
}

const noticeEllipsis = "..."

// truncateRunes hard-bounds text to limit runes, counting the ellipsis inside
// the limit so emitted notices and details satisfy their stated bounds.
func truncateRunes(text string, limit int) string {
	if limit <= 0 {
		return ""
	}
	runes := []rune(text)
	if len(runes) <= limit {
		return text
	}
	if limit <= len(noticeEllipsis) {
		return string(runes[:limit])
	}
	return fmt.Sprintf("%s%s", string(runes[:limit-len(noticeEllipsis)]), noticeEllipsis)
}

// infoFilterCore drops Info entries from the lightweight agent logger. The
// shared loop dumps the full history (including prompt text and reference data
// URLs) to its logger writer at Info level on error; filtering Info keeps that
// diagnostic dump out of logs while preserving the loop's Debug/Error records.
type infoFilterCore struct {
	zapcore.Core
}

func (c *infoFilterCore) Check(entry zapcore.Entry, checked *zapcore.CheckedEntry) *zapcore.CheckedEntry {
	if entry.Level == zapcore.InfoLevel {
		return checked
	}
	return c.Core.Check(entry, checked)
}

func (c *infoFilterCore) With(fields []zapcore.Field) zapcore.Core {
	return &infoFilterCore{Core: c.Core.With(fields)}
}

func newSubagentLogger() *logging.Logger {
	base := logging.GetLogger().WithString("component", "imageagent-subagent")
	filtered := base.WithOptions(zap.WrapCore(func(core zapcore.Core) zapcore.Core {
		return &infoFilterCore{Core: core}
	}))
	return &logging.Logger{SugaredLogger: filtered}
}
