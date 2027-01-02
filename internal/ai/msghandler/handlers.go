package msghandler

import (
	"context"
	"encoding/json"
	"fmt"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"math/rand"
	"strconv"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/notifier"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/steering"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/attachfiles"
	"github.com/hornwind/tg-harness/internal/ai/tools/contextcompaction"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendmessage"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendsticker"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Compile-time check: Ensure MessageHandler implements AccumulationClearer
var _ tools.AccumulationClearer = (*MessageHandler)(nil)

var (
	log                 = logging.GetLogger()
	handlerStorage      *MessageHandler
	once                sync.Once
	randSrc             = rand.New(rand.NewSource(time.Now().UnixNano()))
	compactedContextKey = "compacted_context"
	pinnedMemoryKey     = "pinned_memory"
	contextLengthKey    = "context_length"
)

type MessageHandler struct {
	storage models.Repository
	// executor for long-liing tools
	toolExecutor *tools.ToolExecutor
	// initErr records a tool executor construction failure so startup can
	// abort instead of running without any tools.
	initErr error
	// state manager for request-scoped disposable tools
	stateManager      requeststate.RequestStateManager
	userContextMu     sync.RWMutex
	userContextReader UserContextReader
}

func NewMessageHandler(storage models.Repository) *MessageHandler {
	once.Do(func() {
		// Initialize tool executor with repository
		toolExecutor, err := tools.NewToolExecutor(storage)
		var initErr error
		if err != nil {
			log.WithError(err).Error("Failed to initialize tool executor")
			initErr = err
			toolExecutor = nil
		}

		// Initialize request state manager for disposable tools
		stateManager := requeststate.GetSharedManager()
		log.Info("initialized request state manager for disposable tools")

		handlerStorage = &MessageHandler{
			storage:      storage,
			toolExecutor: toolExecutor,
			initErr:      initErr,
			stateManager: stateManager,
		}
		log.Info("initialized message handler singleton with request-scoped state management")

		// Register tool factories after MessageHandler is fully initialized
		// This happens inside MessageHandler constructor to avoid import cycles
		if toolExecutor != nil {
			mh := handlerStorage // Self-reference to initialized MessageHandler

			// Register ContextCompactionTool factory
			tool := contextcompaction.NewContextCompactionTool(mh)
			if err := toolExecutor.RegisterTool(tool); err != nil {
				log.WithError(err).Warn("Failed to register context compaction tool")
			} else {
				log.Info("Context compaction tool registered successfully")
			}
		}

		// Set PostCompileFunc on wiki pipeline singleton to store wiki index
		// as a system_reminder message after successful compilation.
		// Temporarily disabled
		// pipeline.Get().PostCompileFunc = func(chatID int64) {
		// 	appendWikiIndexToContext(handlerStorage.storage, chatID)
		// }
	})
	return handlerStorage
}

func GetMessageHandler() *MessageHandler {
	return handlerStorage
}

// GetToolExecutor returns the tool executor instance for external tool registration
func (mh *MessageHandler) GetToolExecutor() *tools.ToolExecutor {
	return mh.toolExecutor
}

// InitError returns the tool executor initialization failure recorded by
// NewMessageHandler, or nil when initialization succeeded.
func (mh *MessageHandler) InitError() error {
	if mh == nil {
		return nil
	}
	return mh.initErr
}

// CloseToolExecutor closes the ToolExecutor and cleans up MCP connections
func CloseToolExecutor() error {
	te := handlerStorage.toolExecutor
	if te != nil {
		return te.Close()
	}
	return nil
}

func (mh *MessageHandler) HandleImmediateResponse(ctx context.Context, chatID int64, carriage *models.Carriage) (*models.Carriage, error) {
	ctx, poll := steering.Consume(ctx)
	ctx, sender := sendmessage.Consume(ctx)
	ctx, stickerSender := sendsticker.Consume(ctx)
	var steeringRun *chatSteeringRun
	if poll != nil || sender != nil || stickerSender != nil {
		steeringRun = &chatSteeringRun{poll: poll, sender: sender, stickerSender: stickerSender, accumulationOwned: ctx.Value(accumulationOwnerKey{}) == true}
	}
	// Extract request ID from context and setup cleanup when the entire request completes
	requestID, hasRequestID := requeststate.GetRequestIDFromContext(ctx)
	if hasRequestID {
		log.WithString("requestID", requestID).
			WithInt64("chatID", chatID).
			Debug("Starting immediate response with request lifecycle")

		// Setup cleanup when the entire request completes (not just tool calls)
		defer func() { _ = mh.stateManager.CleanupRequest(requestID) }()
	} else {
		log.Warn("No request ID found in context, request-scoped state cleanup will not occur")
	}

	msgsToStore := make([]models.Message, 0, 2)

	notifier := notifier.GetNotifier()
	notifier.Notify(chatID)

	// replacement start
	// Skill injection
	injectAdditionalSkills := make([]string, 0)
	if carriage.MsgType == models.MsgTypeSummary {
		injectAdditionalSkills = append(injectAdditionalSkills, "summary-answering-rules")
	}

	backend, backendErr := core.GetBackendRegistry().GetBackend("default")
	var buildOpts []ctxbuild.Option
	if backendErr == nil && backend != nil {
		buildOpts = append(buildOpts, ctxbuild.WithChatTarget(backend.ChatOrigin()))
	}
	msgs, composition, err := mh.ctxBuild(ctx, chatID, injectAdditionalSkills, buildOpts...)
	if err != nil {
		// Fail closed: without the built rules and history a turn must never
		// look normal. Skip enrichment, backend lookup, generation, tools,
		// and persistence entirely; the next request retries the build.
		return nil, fmt.Errorf(
			"skipping answer generation for chat %d: context build failed: %w",
			chatID, err,
		)
	}
	prefixLen := len(msgs)
	if backendErr != nil {
		return nil, backendErr
	}
	if backend == nil || backend.GetLLM() == nil {
		return nil, fmt.Errorf("failed to get default backend")
	}

	durableIncoming := durableIncomingMessage(carriage)
	lastMsg, err := mh.prepareIncoming(ctx, chatID, carriage)
	if err != nil {
		return nil, err
	}
	if steeringRun != nil && steeringRun.poll != nil {
		if err := mh.persistIncoming(chatID, &durableIncoming); err != nil {
			return nil, err
		}
	} else {
		msgsToStore = append(msgsToStore, durableIncoming)
	}
	// conversationContext = append(conversationContext, lastMsg)
	cm := make([]llms.ChatMessage, 0, 1)
	cm = append(cm, lastMsg)
	userMsg := ChatMessagesToMessageContents(cm)
	msgs = append(msgs, userMsg...)

	// replacement end

	// One fresh context-status tracker per message execution, taking its
	// capacity from this resolved default backend with no second lookup.
	// Every reply and accumulation message funnels through this handler, so
	// the binding happens once per message, not per type dispatch. Helper
	// sub-generations bind their own fresh trackers and shadow this one
	// for their scope only. A zero or negative capacity silently disables
	// percentage checking while the status tool stays callable.
	ctx = contextstatus.Bind(ctx, contextstatus.New(int64(backend.GetContextLength()), contextstatus.InjectOn))

	log.WithInt("conversationContext length", len(msgs)).Debug()
	historyptr := &msgs

	// Get tools from tool executor
	var toolsList []llms.Tool
	if mh.toolExecutor != nil {
		toolsList = mh.toolExecutor.GetToolSchemas()
		if sender == nil || stickerSender == nil {
			filtered := make([]llms.Tool, 0, len(toolsList))
			for _, tool := range toolsList {
				if tool.Function != nil {
					if sender == nil && tool.Function.Name == sendmessage.Name {
						continue
					}
					if stickerSender == nil && tool.Function.Name == sendsticker.Name {
						continue
					}
				}
				filtered = append(filtered, tool)
			}
			toolsList = filtered
		}
		log.WithInt("toolsCount", len(toolsList)).Debug("Loaded tools from executor")
	} else {
		toolsList = make([]llms.Tool, 0)
		log.Warn("No tool executor available, using empty tool list")
	}

	// Calculate scaled parameters based on context utilization
	params, err := mh.calculateScaledParameters(chatID, backend)
	if err != nil {
		log.WithError(err).WithInt64("chatID", chatID).
			Warn("failed to calculate scaled parameters, using defaults")
		// Fall back to fixed backend values
		params = core.ScaledParameters{
			Temperature:      float64(backend.GetTemperature()),
			TopP:             float64(backend.GetTopP()),
			FrequencyPenalty: float64(backend.GetFrequencyPenalty()),
			PresencePenalty:  float64(backend.GetPresencePenalty()),
		}
	}

	backendName := backend.GetName()
	if backendName == "" {
		backendName = "unknown"
		log.WithString("component", "metrics").
			WithString("backend", backendName).
			Warn("backend name empty; falling back to unknown")
	}
	stage := newTurnStage(backend.ChatOrigin())
	stage.prefixLen, stage.composition = prefixLen, composition
	llmStart := time.Now()
	log.WithInt64("chatID", chatID).Debug("LLM call started")
	resp0, err := trackLLMCall(chatID, backendName, true, func() (*llms.ContentResponse, error) {
		return generateOnChatWorker(ctx, backend, *historyptr, chatGenerationOptions(backend, params, toolsList)...)
	})
	if err != nil {
		log.WithError(err).Error("Error generating content")
		return nil, fmt.Errorf("failed to generate content: %w", err)
	}
	logMainReasoningContent(chatID, backendName, resp0)

	log.WithInt64("chatID", chatID).
		WithInt64("elapsedMs", time.Since(llmStart).Milliseconds()).
		Debug("LLM call finished")

	resp0tt := mh.parseCurrentContextLength(resp0.Choices[0].GenerationInfo)

	_ = mh.storeContextLength(chatID, resp0tt)

	// Bind the main scope before selecting the catalog for isolated delegates.
	if _, ok := requeststate.ToolScopeFromContext(ctx); !ok {
		ctx = requeststate.WithToolScope(ctx, requeststate.ScopeMain)
	}
	resp, err := mh.toolCallHandler(ctx, chatID, backend, historyptr, &toolsList, resp0, params, true, steeringRun, stage, generateOnChatWorker)
	if err != nil {
		return nil, fmt.Errorf("process failed in toolCallHandler: %w", err)
	}

	stagedRows, err := stage.build()
	if err != nil {
		return nil, fmt.Errorf("failed to encode generated history: %w", err)
	}
	msgsToStore = append(msgsToStore, stagedRows...)

	msgFromLLM := &models.Message{
		ID:               0,
		Username:         config.GetConfig().CharacterName,
		Role:             "assistant",
		Text:             resp.Choices[0].Content,
		Instructions:     "",
		RelatedMsg:       "",
		ReasoningContent: resp.Choices[0].ReasoningContent,
	}

	if err := validateMessageBatch(msgsToStore); err != nil {
		return nil, fmt.Errorf("failed to validate message batch: %w", err)
	}

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return nil, fmt.Errorf("failed to get context bucket %s: %w", bucketName, err)
	}
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("response generation canceled before persistence: %w", err)
	}

	if turn := accumulationTurnFrom(ctx); turn != nil {
		commitStore, ok := ctxBkt.(accumulationTurnStorage)
		if !ok {
			return nil, fmt.Errorf("context bucket %s does not support atomic accumulation turn commit; history was not modified", bucketName)
		}
		if err := commitStore.CommitAccumulationTurn(msgsToStore, ackIntentKey, turn.expected, turn.committed); err != nil {
			return nil, fmt.Errorf("failed to commit accumulation turn: %w", err)
		}
	} else if err := ctxBkt.StoreMessages("", msgsToStore); err != nil {
		return nil, fmt.Errorf("failed to store messages: %w", err)
	}

	if err = mh.checkContextLength(ctx, chatID, resp.Choices[0].GenerationInfo); err != nil {
		log.Errorf("Error checking and compacting context: %v", err)
	}

	var attachedFiles []string
	if hasRequestID {
		attachedFiles = mh.drainAttachments(requestID)
	}

	if (carriage.MsgType == models.MsgTypeReply || carriage.MsgType == models.MsgTypeMention) && carriage.ReplyTo != 0 {
		return &models.Carriage{
			ChatID:    chatID,
			ReplyTo:   carriage.ReplyTo,
			MsgType:   models.MsgTypeReplyResponse,
			Recipient: carriage.Recipient,
			Msg:       msgFromLLM,
			Files:     attachedFiles,
		}, nil
	}

	return &models.Carriage{
		ChatID:    chatID,
		MsgType:   models.MsgTypeIntervalResponse,
		Recipient: carriage.Recipient,
		Msg:       msgFromLLM,
		Files:     attachedFiles,
	}, nil
}

// drainAttachments moves this request's pending attach_files entries onto
// the outgoing carriage and clears the accumulator. The deferred
// CleanupRequest remains the safety net for state the drain never saw.
func (mh *MessageHandler) drainAttachments(requestID string) []string {
	if requestID == "" {
		return nil
	}
	state, ok := mh.stateManager.GetState(requestID, attachfiles.ToolName)
	if !ok {
		return nil
	}
	fl, ok := state.(*attachfiles.FileList)
	if !ok {
		log.WithString("tool", attachfiles.ToolName).
			WithString("requestID", requestID).
			Warn("unexpected state type for attach_files, skipping drain")
		return nil
	}
	files := fl.Snapshot()
	if len(files) == 0 {
		return nil
	}
	fl.Clear()
	return files
}

func isBothEmptyChoice(choice *llms.ContentChoice) bool {
	return len(choice.ToolCalls) == 0 && choice.Content == ""
}

// generateContinuation runs one continuation model call with the existing
// configured options and metrics observation.
func generateContinuation(ctx context.Context, chatID int64, backend *core.Backend, history []llms.MessageContent, toolsList []llms.Tool, params core.ScaledParameters, recordTokens bool, generate generationFunc) (*llms.ContentResponse, error) {
	backendName := backend.GetName()
	if backendName == "" {
		backendName = "unknown"
		log.WithString("component", "metrics").
			WithString("backend", backendName).
			Warn("backend name empty; falling back to unknown")
	}
	llmStart := time.Now()
	log.WithInt64("chatID", chatID).Debug("LLM call started")
	resp, err := trackLLMCall(chatID, backendName, recordTokens, func() (*llms.ContentResponse, error) {
		return generate(ctx, backend, history, chatGenerationOptions(backend, params, toolsList)...)
	})
	if err != nil {
		return nil, err
	}
	if recordTokens {
		logMainReasoningContent(chatID, backendName, resp)
	}
	log.WithInt64("chatID", chatID).
		WithInt64("elapsedMs", time.Since(llmStart).Milliseconds()).
		Debug("LLM call finished")
	return resp, nil
}

func logMainReasoningContent(chatID int64, backendName string, resp *llms.ContentResponse) {
	if resp == nil || len(resp.Choices) == 0 || resp.Choices[0] == nil {
		return
	}
	reasoningContent := extractReasoningContent(resp)
	if reasoningContent == "" {
		return
	}
	log.WithInt64("chatID", chatID).
		WithString("backend", backendName).
		WithString("reasoningContent", reasoningContent).
		Debug("LLM returned reasoning content")
}

func (mh *MessageHandler) toolCallHandler(ctx context.Context, chatID int64, backend *core.Backend, historyptr *[]llms.MessageContent, toolsList *[]llms.Tool, firstResp *llms.ContentResponse, params core.ScaledParameters, recordTokens bool, steeringRun *chatSteeringRun, stage *turnStage, generate generationFunc) (*llms.ContentResponse, error) {
	c := ctxbuild.Composition{ProtectedStatic: len(*historyptr)}
	n := len(*historyptr)
	if stage != nil && recordTokens {
		c, n = stage.composition, stage.prefixLen
	}
	return mh.runToolRounds(ctx, chatID, backend, historyptr, toolsList, firstResp, params, recordTokens, steeringRun, stage, generate, c, n)
}

func (mh *MessageHandler) runToolRounds(ctx context.Context, chatID int64, backend *core.Backend, historyptr *[]llms.MessageContent, toolsList *[]llms.Tool, firstResp *llms.ContentResponse, params core.ScaledParameters, recordTokens bool, steeringRun *chatSteeringRun, stage *turnStage, generate generationFunc, composition ctxbuild.Composition, prefixLen int) (*llms.ContentResponse, error) {
	if firstResp == nil || len(firstResp.Choices) == 0 || firstResp.Choices[0] == nil {
		return nil, fmt.Errorf("LLM returned no response choices")
	}
	choice := firstResp.Choices[0]

	// A both-empty response is a superseded attempt: observe its usage,
	// discard it without staging or appending a placeholder, and retry once
	// against clean history. A second empty answer fails closed.
	if isBothEmptyChoice(choice) {
		observeAndInjectStatus(ctx, firstResp)
		if err := ctx.Err(); err != nil {
			return nil, fmt.Errorf("empty response retry canceled: %w", err)
		}
		retryResp, err := generateContinuation(ctx, chatID, backend, *historyptr, *toolsList, params, recordTokens, generate)
		if err != nil {
			log.WithError(err).Error("Error generating content after empty response")
			return nil, fmt.Errorf("failed to regenerate content after empty response: %w", err)
		}
		if retryResp == nil || len(retryResp.Choices) == 0 || retryResp.Choices[0] == nil {
			return nil, fmt.Errorf("LLM returned no response choices after empty response")
		}
		if isBothEmptyChoice(retryResp.Choices[0]) {
			return nil, fmt.Errorf("LLM returned empty response after retry")
		}
		return mh.runToolRounds(ctx, chatID, backend, historyptr, toolsList, retryResp, params, recordTokens, steeringRun, stage, generate, composition, prefixLen)
	}

	var pending *stagedGeneration
	if stage != nil {
		var err error
		pending, err = stage.acceptChoice(choice)
		if err != nil {
			return nil, err
		}
	}

	// Record this response's token usage as the current observation and
	// append at most one synthetic status call, before the assistant
	// message reaches history. Terminal responses and the both-empty
	// regenerate path fall through this too: observed, never injected.
	synthetic := observeAndInjectStatus(ctx, firstResp)
	if pending != nil && synthetic != nil {
		if err := pending.addSynthetic(*synthetic, "context_status"); err != nil {
			return nil, fmt.Errorf("context_status synthetic call is incomplete: %w", err)
		}
	}

	// If no tool calls and we have content, return immediately.
	if len(choice.ToolCalls) == 0 {
		log.Debug("No tool calls found in first response")
		return firstResp, nil
	}
	if mh.toolExecutor == nil {
		return nil, fmt.Errorf("cannot execute %d tool call(s): tool executor is unavailable", len(choice.ToolCalls))
	}
	toolCalls := choice.ToolCalls

	// Add first response to history
	// historyptr = updateMessageHistory(historyptr, firstResp)
	updateMessageHistoryPtr(true, historyptr, firstResp)
	assistantIndex := len(*historyptr) - 1

	// Execute tool calls from first response. Known per-tool failures are
	// recorded as error responses, while infrastructure errors or missing
	// outcomes fail closed before any continuation request.
	c := composition
	if assistantIndex < prefixLen {
		c.EligibleInherited = -1
	} else {
		c.EligibleInherited += assistantIndex - prefixLen
	}
	parent := delegatetask.Parent{Tools: *toolsList, Backend: backend, Sampling: params, ReplayReasoning: true}
	if scope, ok := requeststate.ToolScopeFromContext(ctx); ok && scope == requeststate.ScopeMain {
		parent.Catalog = toolsearch.ActiveSet().Catalog(requeststate.ScopeSubagentLeaf)
	}
	processor := delegatetask.BindChatRound(parent, mh.toolExecutor, (*historyptr)[:assistantIndex], c)
	outcomes, err := executeToolCallsWithOutcomes(ctx, sendingProcessor{processor: processor, sender: senderForRun(steeringRun), stickerSender: stickerSenderForRun(steeringRun)}, toolCalls, historyptr)
	if err != nil {
		log.WithError(err).Error("Failed to execute tool calls")
		return nil, fmt.Errorf("failed to execute tool calls: %w", err)
	}
	if len(outcomes) != len(toolCalls) {
		return nil, fmt.Errorf("tool execution returned %d outcomes for %d tool calls", len(outcomes), len(toolCalls))
	}
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("tool execution canceled before continuation: %w", err)
	}
	if pending != nil {
		if err := stageToolOutcomes(historyptr, outcomes, pending); err != nil {
			return nil, err
		}
	}

	if steeringRun != nil && steeringRun.poll != nil && len(toolCalls) > 0 {
		if err := mh.injectSteering(ctx, chatID, steeringRun, historyptr, assistantIndex); err != nil {
			return nil, err
		}
		if pending != nil && steeringRun.lastInjection != nil {
			injected := steeringRun.lastInjection
			pending.synthetic = append(pending.synthetic, injected.call)
			pending.addResult(injected.call.CallID, injected.call.Name, injected.output, nil)
		}
	}
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("continuation canceled: %w", err)
	}

	// Generate final response with tool results included in history.
	finalResp, err := generateContinuation(ctx, chatID, backend, *historyptr, *toolsList, params, recordTokens, generate)
	if err != nil {
		log.WithError(err).Error("Error generating final content")
		return nil, fmt.Errorf("failed to generate final content: %w", err)
	}
	if finalResp == nil || len(finalResp.Choices) == 0 || finalResp.Choices[0] == nil {
		return nil, fmt.Errorf("LLM returned no response choices")
	}

	// A both-empty continuation is another superseded attempt: route it
	// through the same discard-and-retry path instead of staging it.
	if isBothEmptyChoice(finalResp.Choices[0]) {
		return mh.runToolRounds(ctx, chatID, backend, historyptr, toolsList, finalResp, params, recordTokens, steeringRun, stage, generate, composition, prefixLen)
	}

	// If we have more tool calls, execute them recursively
	if len(finalResp.Choices[0].ToolCalls) > 0 {
		log.Debug("More tool calls in final response, recursing...")
		return mh.runToolRounds(ctx, chatID, backend, historyptr, toolsList, finalResp, params, recordTokens, steeringRun, stage, generate, composition, prefixLen)
	}

	// Terminal response: final answers update the usage view too, but
	// never receive a synthetic call (the tool-call list is empty).
	var terminal *stagedGeneration
	if stage != nil {
		terminal, err = stage.acceptChoice(finalResp.Choices[0])
		if err != nil {
			return nil, err
		}
	}
	synthetic = observeAndInjectStatus(ctx, finalResp)
	if terminal != nil && synthetic != nil {
		if err := terminal.addSynthetic(*synthetic, "context_status"); err != nil {
			return nil, fmt.Errorf("context_status synthetic call is incomplete: %w", err)
		}
	}

	log.Debug("Generated final response")
	return finalResp, nil
}

func stageToolOutcomes(historyptr *[]llms.MessageContent, outcomes []bool, pending *stagedGeneration) error {
	if len(outcomes) == 0 {
		return nil
	}
	start := len(*historyptr) - len(outcomes)
	if start < 0 {
		return fmt.Errorf("tool outcome history is inconsistent")
	}
	for i, isError := range outcomes {
		message := (*historyptr)[start+i]
		if message.Role != llms.ChatMessageTypeTool || len(message.Parts) != 1 {
			return fmt.Errorf("tool result %d is not a single tool response", i)
		}
		response, ok := message.Parts[0].(llms.ToolCallResponse)
		if !ok {
			return fmt.Errorf("tool result %d has an unexpected content type", i)
		}
		knownError := isError
		pending.addResult(response.ToolCallID, response.Name, response.Content, &knownError)
	}
	return nil
}

// observeAndInjectStatus records the first choice's token usage as the
// current observation for the execution-bound tracker and, when the
// automatic policy allows, appends one synthetic context_status call after
// all model-supplied calls. It runs before the assistant message is
// appended to history and never advances the notification watermark: the
// watermark moves only when the status tool successfully reports, inside
// the tool's own Call.
func observeAndInjectStatus(ctx context.Context, resp *llms.ContentResponse) *llms.ToolCall {
	if resp == nil || len(resp.Choices) == 0 {
		// Failed generation or missing choices: keep the caller's
		// existing handling; no observation, no injection.
		return nil
	}
	tracker, ok := contextstatus.FromContext(ctx)
	if !ok {
		return nil
	}
	// Choices holds pointers, so choice aliases the shared response struct
	// and the in-place append below mutates the response itself.
	choice := resp.Choices[0]
	tracker.Observe(choice.GenerationInfo["TotalTokens"])
	if len(choice.ToolCalls) == 0 {
		// Final answers stay final: no model roundtrip is added solely
		// to report utilization.
		return nil
	}
	names := make([]string, 0, len(choice.ToolCalls))
	for _, tc := range choice.ToolCalls {
		if tc.FunctionCall != nil {
			names = append(names, tc.FunctionCall.Name)
		}
	}
	if !tracker.ShouldInject(names) {
		return nil
	}
	// One synthetic call after all model-supplied calls. The type field is
	// serialized without omitempty, so an empty type would emit "type":""
	// and providers would reject the replayed call.
	call := llms.ToolCall{
		ID:   fmt.Sprintf("call_ctxstatus_%d", time.Now().UnixNano()),
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      contextstatus.ToolName,
			Arguments: "{}",
		},
	}
	choice.ToolCalls = append(choice.ToolCalls, call)
	return &call
}

// executeToolCalls executes a list of tool calls and adds their responses to history
func (mh *MessageHandler) executeToolCalls(ctx context.Context, toolCalls []llms.ToolCall, history *[]llms.MessageContent) error {
	if mh.toolExecutor == nil {
		log.Warn("No tool executor available, cannot execute tools")
		return nil
	}

	return executeToolCallsWith(ctx, mh.toolExecutor, toolCalls, history)
}

// cleanupAccumulationAfterResponse performs cleanup of the accumulation bucket after successful response generation.
//
// This function implements the cleanup phase of the reply message workflow. After a reply has been
// successfully generated with context injection, the accumulated messages that were used for
// summarization are cleared to prevent memory buildup and ensure clean state for the next
// accumulation cycle.
//
// Parameters:
//   - ctx: Context for operation cancellation and timeout handling
//   - chatID: Unique identifier for the chat whose accumulation should be cleared
//
// Cleanup Strategy:
// The function uses StoreAndSwitchContext with an empty slice to clear the "accumulation"
// prefix in the context bucket. This approach is atomic and ensures that the accumulation
// state is consistently reset without affecting other conversation data.
//
// Error Handling:
// This function now returns errors to comply with the AccumulationClearer interface.
// All errors are still logged for monitoring and debugging.
//
// Returns:
//   - error: Context error if context is canceled, error if cleanup fails, nil on success
func (mh *MessageHandler) CleanupAccumulation(ctx context.Context, chatID int64) error {
	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithString("operation", "cleanupAccumulation").
		Debug("Starting accumulation cleanup after successful response")

	// Check for context cancellation before proceeding with cleanup
	if ctx.Err() != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(ctx.Err()).
			Debug("Context canceled, skipping accumulation cleanup")
		return ctx.Err()
	}

	// Convert chatID to bucket name string for storage layer interaction
	bucketName := strconv.FormatInt(chatID, 10)

	// Retrieve context bucket for this chat's storage operations
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		// Log bucket retrieval failure and return error
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Warn("Failed to get context bucket for accumulation cleanup")
		return err
	}

	// Validate bucket before attempting operations
	if ctxBkt == nil {
		err := fmt.Errorf("context bucket is nil for chat %s", bucketName)
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Warn("Context bucket is nil, cannot perform accumulation cleanup")
		return err
	}

	// Clear accumulated messages using atomic StoreAndSwitchContext operation
	// The empty slice effectively resets the accumulation state without affecting other prefixes
	err = ctxBkt.StoreAndSwitchContext("accumulation", []*models.Message{})
	if err != nil {
		// Log cleanup failure and return error
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Warn("Failed to cleanup accumulation bucket")
		return err
	}

	// Log successful cleanup for monitoring and debugging
	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		Info("Successfully cleaned up accumulation bucket")

	return nil
}

func updateMessageHistoryPtr(addReasonong bool, messageHistory *[]llms.MessageContent, resp *llms.ContentResponse) {
	respchoice := resp.Choices[0]
	parts := make([]string, 0, 1)
	if respchoice.Content != "" {
		parts = append(parts, respchoice.Content)
	}
	// Match the storage converter's trim of the joined text parts exactly,
	// so the text sent in follow-up rounds is byte-identical to the stored
	// and replayed form.
	// if text := strings.TrimSpace(respchoice.Content); text != "" {
	// 	parts = append(parts, text)
	// }
	// if respchoice.ReasoningContent != "" && addReasonong {
	// 	log.WithString("reasoningContent", respchoice.ReasoningContent).Debug("updateMessageHistoryPtr add")
	// 	parts = append(parts, respchoice.ReasoningContent)
	// }

	assistantResponse := llms.TextParts(llms.ChatMessageTypeAI, parts...)
	for _, tc := range respchoice.ToolCalls {
		assistantResponse.Parts = append(assistantResponse.Parts, tc)
	}
	if respchoice.ReasoningContent != "" && addReasonong {
		assistantResponse.ReasoningContent = respchoice.ReasoningContent
	}

	*messageHistory = append(*messageHistory, assistantResponse)
}

// -------------------- Durable two-phase accumulation acknowledgment --------------------

// ackIntentKey is the raw chat-bucket key (beside tasks and
// compacted_context) holding the consuming turn's acknowledgment intent;
// the value is the shared storage contract, also read by the worker.
const ackIntentKey = ctxbuild.KeyAccumulationAckIntent

// Stages of the two-phase commit: generating is written before any
// summarization or generation; committed is written after the replacement
// history has been persisted.
const (
	ackStageGenerating = "generating"
	ackStageCommitted  = "committed"
)

// ackRetryInterval spaces the bounded acknowledgment retries; it is a
// variable so tests can shorten it.
var ackRetryInterval = 500 * time.Millisecond

// ackRetryLimit bounds the retries of one acknowledgment step within a turn.
const ackRetryLimit = 10

// accumulationAckStorage is the structural storage capability the two-phase
// acknowledgment needs: identity-bearing reads, identity-based removal, and
// raw root-key access for the intent record itself. The check is
// structural, not concrete: any bucket providing these operations can serve
// the protocol, including transient-failure test adapters.
type accumulationAckStorage interface {
	GetCurrentContextWithKeys(string) ([]bboltstor.KeyedMessage, error)
	GetCurrentContextWithNormalizedTimestamps(string, time.Time) ([]bboltstor.KeyedMessage, error)
	RemoveRecordsByIdentities(string, []bboltstor.RecordIdentity) error
	Set(string, []byte) error
	Get(string) ([]byte, error)
}

// ackIntent records which accumulation records a consuming turn has taken
// and how far the turn progressed.
type ackIntent struct {
	Identities []bboltstor.RecordIdentity `json:"identities"`
	Stage      string                     `json:"stage"`
}

// accumulationTurnStorage is the structural storage capability the consuming
// turn needs: identity-bearing acknowledgment plus one atomic compare-and-swap
// commit of the replacement history and the committed intent stage.
type accumulationTurnStorage interface {
	accumulationAckStorage
	CommitAccumulationTurn(messages []models.Message, key string, expected, committed []byte) error
}

// accumulationTurnCapability resolves the atomic turn-commit capability,
// refusing to consume records through a bucket that cannot support it.
func accumulationTurnCapability(b models.ContextBucket) (accumulationTurnStorage, error) {
	store, ok := b.(accumulationTurnStorage)
	if !ok {
		return nil, fmt.Errorf(
			"context bucket does not support atomic accumulation turn commit (history append with intent stage); refusing to consume accumulation records",
		)
	}
	return store, nil
}

// accumulationAckCapability resolves the acknowledgment storage capability
// from a context bucket, refusing to consume records through a bucket that
// cannot support identity-based acknowledgment.
func accumulationAckCapability(b models.ContextBucket) (accumulationAckStorage, error) {
	store, ok := b.(accumulationAckStorage)
	if !ok {
		return nil, fmt.Errorf(
			"context bucket does not support accumulation acknowledgment (identity read and removal); refusing to consume accumulation records",
		)
	}
	return store, nil
}

func encodeAckIntent(identities []bboltstor.RecordIdentity, stage string) ([]byte, error) {
	data, err := json.Marshal(ackIntent{Identities: identities, Stage: stage})
	if err != nil {
		return nil, err
	}
	return data, nil
}

// clearAckIntent removes the intent record using the store's empty-value
// deletion semantics.
func clearAckIntent(store accumulationAckStorage) error {
	return store.Set(ackIntentKey, nil)
}

// readAckIntent decodes the stored intent. An empty value means no intent.
// A corrupt value or unknown stage fails closed with an actionable error
// naming the key and chat; the intent must be inspected and removed
// manually before new consuming turns run. No message content is exposed -
// identities and counts appear in logs only.
func readAckIntent(chatID int64, store accumulationAckStorage) (*ackIntent, error) {
	raw, err := store.Get(ackIntentKey)
	if err != nil {
		return nil, fmt.Errorf(
			"failed to read accumulation ack intent key %s for chat %d: %w",
			ackIntentKey, chatID, err,
		)
	}
	if len(raw) == 0 {
		return nil, nil //nolint:nilnil // an empty value means no intent was recorded
	}
	var intent ackIntent
	if err := json.Unmarshal(raw, &intent); err != nil {
		log.WithInt64("chatID", chatID).
			WithString("key", ackIntentKey).
			WithError(err).
			Error("accumulation ack intent is corrupt")
		return nil, fmt.Errorf(
			"accumulation ack intent key %s for chat %d is corrupt: inspect and remove it manually before new accumulation turns run",
			ackIntentKey, chatID,
		)
	}
	switch intent.Stage {
	case ackStageGenerating, ackStageCommitted:
	default:
		log.WithInt64("chatID", chatID).
			WithString("key", ackIntentKey).
			WithString("stage", intent.Stage).
			WithInt("identityCount", len(intent.Identities)).
			Error("accumulation ack intent has unknown stage")
		return nil, fmt.Errorf(
			"accumulation ack intent key %s for chat %d has unknown stage %q: inspect and remove it manually before new accumulation turns run",
			ackIntentKey, chatID, intent.Stage,
		)
	}
	return &intent, nil
}

// ackRetry runs one acknowledgment step with bounded, cancellation-aware
// retries. Every step is idempotent: removal of already-missing identities
// and repeated stage or clear writes are all no-ops.
func ackRetry(ctx context.Context, chatID int64, step string, fn func() error) error {
	for attempt := 0; ; attempt++ {
		err := fn()
		if err == nil {
			return nil
		}
		if ctx.Err() != nil {
			return fmt.Errorf("accumulation ack %s aborted for chat %d: %w", step, chatID, ctx.Err())
		}
		if attempt >= ackRetryLimit {
			return fmt.Errorf(
				"accumulation ack %s failed for chat %d after %d retries: %w",
				step, chatID, attempt, err,
			)
		}
		log.WithInt64("chatID", chatID).
			WithString("step", step).
			WithInt("attempt", attempt).
			WithError(err).
			Warn("accumulation ack step failed, retrying")
		select {
		case <-ctx.Done():
			return fmt.Errorf("accumulation ack %s aborted for chat %d: %w", step, chatID, ctx.Err())
		case <-time.After(ackRetryInterval):
		}
	}
}

// acknowledgeAccumulation removes exactly the intent's identities from the
// active accumulation bucket and then clears the intent. Removal failures
// and a clear failing after a successful removal both retry idempotently:
// missing identities are no-ops, so the retry converges without redoing
// any generation.
func acknowledgeAccumulation(ctx context.Context, chatID int64, store accumulationAckStorage, identities []bboltstor.RecordIdentity) error {
	if err := ackRetry(ctx, chatID, "remove consumed records", func() error {
		return store.RemoveRecordsByIdentities("accumulation", identities)
	}); err != nil {
		return err
	}
	return ackRetry(ctx, chatID, "clear intent", func() error {
		return clearAckIntent(store)
	})
}

// recoverAckIntent completes a leftover intent before a new snapshot is
// taken: a committed intent is acknowledged without regeneration; a
// generating intent is left for the normal retry when its records still
// exist; a generating intent whose records no longer exist is cleared as a
// no-op. Every recovery or storage error blocks the new snapshot.
func recoverAckIntent(ctx context.Context, chatID int64, store accumulationAckStorage) error {
	intent, err := readAckIntent(chatID, store)
	if err != nil || intent == nil {
		return err
	}

	log.WithInt64("chatID", chatID).
		WithString("stage", intent.Stage).
		WithInt("identityCount", len(intent.Identities)).
		Info("recovering accumulation ack intent")

	if intent.Stage == ackStageCommitted {
		return acknowledgeAccumulation(ctx, chatID, store, intent.Identities)
	}

	// Generating stage: the turn never committed its history, so the records
	// stay reusable - unless none of them survives, in which case the intent
	// is stale and clears as a no-op.
	keyed, err := store.GetCurrentContextWithKeys("accumulation")
	if err != nil {
		return fmt.Errorf(
			"failed to inspect accumulation records for chat %d during ack recovery: %w",
			chatID, err,
		)
	}
	current := make(map[bboltstor.RecordIdentity]struct{}, len(keyed))
	for _, km := range keyed {
		current[km.Identity] = struct{}{}
	}
	for _, id := range intent.Identities {
		if _, ok := current[id]; ok {
			return nil
		}
	}
	if err := clearAckIntent(store); err != nil {
		return fmt.Errorf("failed to clear stale accumulation ack intent for chat %d: %w", chatID, err)
	}
	return nil
}

// RecoverAccumulationAck completes a leftover accumulation acknowledgment
// intent for a chat, for example after an actor or process restart. It runs
// before any new consuming snapshot; an unresolved error blocks new
// consuming turns for the chat.
func RecoverAccumulationAck(ctx context.Context, repository models.Repository, chatID int64) error {
	ctxBkt, err := repository.GetCtxBucket(strconv.FormatInt(chatID, 10))
	if err != nil {
		return fmt.Errorf("failed to get context bucket for chat %d during ack recovery: %w", chatID, err)
	}
	if ctxBkt == nil {
		return fmt.Errorf("context bucket for chat %d is nil during ack recovery", chatID)
	}
	store, err := accumulationAckCapability(ctxBkt)
	if err != nil {
		return err
	}
	return recoverAckIntent(ctx, chatID, store)
}
