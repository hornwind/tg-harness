package msghandler

import (
	"context"
	"fmt"
	"math/rand"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/notifier"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/attachfiles"
	"github.com/hornwind/tg-harness/internal/ai/tools/contextcompaction"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/internal/wiki/pipeline"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/tmc/langchaingo/llms"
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
	// state manager for request-scoped disposable tools
	stateManager requeststate.RequestStateManager
	// TODO: add ctxbuild manager
}

func NewMessageHandler(storage models.Repository) *MessageHandler {
	once.Do(func() {
		// Initialize tool executor with repository
		toolExecutor, err := tools.NewToolExecutor(storage)
		if err != nil {
			log.WithError(err).Error("Failed to initialize tool executor")
			// Continue without tool executor - tools won't be available
			toolExecutor = nil
		}

		// Initialize request state manager for disposable tools
		stateManager := requeststate.GetSharedManager()
		log.Info("initialized request state manager for disposable tools")

		handlerStorage = &MessageHandler{
			storage:      storage,
			toolExecutor: toolExecutor,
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
		pipeline.Get().PostCompileFunc = func(chatID int64) {
			appendWikiIndexToContext(handlerStorage.storage, chatID)
		}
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

// CloseToolExecutor closes the ToolExecutor and cleans up MCP connections
func CloseToolExecutor() error {
	te := handlerStorage.toolExecutor
	if te != nil {
		return te.Close()
	}
	return nil
}

func (mh *MessageHandler) HandleImmediateResponse(ctx context.Context, chatID int64, carriage *models.Carriage) (*models.Carriage, error) {
	// Extract request ID from context and setup cleanup when the entire request completes
	requestID, hasRequestID := requeststate.GetRequestIDFromContext(ctx)
	if hasRequestID {
		log.WithString("requestID", requestID).
			WithInt64("chatID", chatID).
			Debug("Starting immediate response with request lifecycle")

		// Setup cleanup when the entire request completes (not just tool calls)
		defer mh.stateManager.CleanupRequest(requestID)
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

	msgs, err := mh.ctxBuild(ctx, chatID, injectAdditionalSkills)

	// conversationContext, err := mh.buildContext(ctx, chatID, injectAdditionalSkills)
	// if err != nil {
	// 	return nil, err
	// }

	// Don't forget to add the last message!
	enrichedMsg := carriage.Msg
	enrichedMsg.Instructions = carriage.Msg.Instructions + "\n" + config.GetConfig().ReplyAnswerPrompt
	// Store the same enriched value the outgoing history carries: the copy is
	// taken after enrichment so send-time and replayed representations are
	// byte-identical.
	msgsToStore = append(msgsToStore, *carriage.Msg)
	lastMsg := bboltstor.ModelToLangchain(enrichedMsg)
	// conversationContext = append(conversationContext, lastMsg)
	cm := make([]llms.ChatMessage, 0, 1)
	cm = append(cm, lastMsg)
	userMsg := ChatMessagesToMessageContents(cm)
	msgs = append(msgs, userMsg...)

	// msgs := ChatMessagesToMessageContents(conversationContext)
	// validateToolCallHistory(msgs)
	// msgs = sanitizeToolCallHistory(msgs)

	// replacement end
	backend, err := core.GetBackendRegistry().GetBackend("default")
	if err != nil {
		return nil, err
	}
	llm := backend.GetLLM()
	if llm == nil {
		return nil, fmt.Errorf("failed to get default backend")
	}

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
		log.WithInt("toolsCount", len(toolsList)).Debug("Loaded tools from executor")
	} else {
		toolsList = make([]llms.Tool, 0)
		log.Warn("No tool executor available, using empty tool list")
	}

	// Calculate scaled parameters based on context utilization
	params, err := mh.calculateScaledParameters(ctx, chatID, backend)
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
	resp0, err := trackLLMCall(chatID, backendName, true, func() (*llms.ContentResponse, error) {
		return llm.GenerateContent(
			ctx,
			*historyptr,
			llms.WithTemperature(params.Temperature),
			llms.WithTools(toolsList),
			llms.WithThinkingBudget(16384),
			llms.WithPresencePenalty(params.PresencePenalty),
			llms.WithFrequencyPenalty(params.FrequencyPenalty),
			llms.WithTopP(params.TopP),
			llms.WithReturnThinking(true),
			llms.WithThinkingMode(backend.GetThinkingMode()),
			llms.WithInterleaveThinking(true),
		)
	})
	if err != nil {
		log.Errorf("Error generating content: %v", err)
		return nil, fmt.Errorf("failed to generate content: %w", err)
	}

	resp0tt := mh.parseCurrentContextLength(resp0.Choices[0].GenerationInfo)

	mh.storeContextLength(ctx, chatID, resp0tt)

	// Store initial history length before toolCallHandler
	historyLenBefore := len(*historyptr)

	// Renew notifier
	// notifier.Notify(chatID)
	resp, err := mh.toolCallHandler(ctx, chatID, backend, historyptr, &toolsList, resp0, params, true)
	if err != nil {
		llms.ShowMessageContents(log, *historyptr)
		return nil, fmt.Errorf("process failed in toolCallHandler: %w", err)
	}

	// Store history length after toolCallHandler
	historyLenAfter := len(*historyptr)

	// log.Debug("Print history after toolCallHandler")

	for i, choice := range resp.Choices {
		log.Debug("choice ", i, " content: ", choice.Content)
	}

	if historyLenAfter > historyLenBefore {
		for i := historyLenBefore; i < historyLenAfter; i++ {
			msgContent := (*historyptr)[i]
			modelMsg := bboltstor.MessageContentToModel(msgContent, config.GetConfig().CharacterName)
			msgsToStore = append(msgsToStore, *modelMsg)
			log.WithString("role", modelMsg.Role).
				WithInt("messageIndex", i).
				Debug("Stored tool chain message to conversation history")
		}
	}

	// msgFromLLM := models.NewMessage(
	// 	false,
	// 	0,
	// 	config.GetConfig().CharacterName,
	// 	"assistant",
	// 	resp.Choices[0].Content,
	// 	"",
	// 	"",
	// )
	msgFromLLM := &models.Message{
		ID:               0,
		Username:         config.GetConfig().CharacterName,
		Role:             "assistant",
		Text:             resp.Choices[0].Content,
		Instructions:     "",
		RelatedMsg:       "",
		ReasoningContent: resp.Choices[0].ReasoningContent,
	}
	if strings.TrimSpace(msgFromLLM.Text) == "" {
		log.WithString("LLM returned empty response, skipping message creation", msgFromLLM.Text).Warn()
	} else {
		msgsToStore = append(msgsToStore, *msgFromLLM)
	}

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return nil, fmt.Errorf("failed to get context bucket %s: %w", bucketName, err)
	}

	if err := ctxBkt.StoreMessages("", msgsToStore); err != nil {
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

func (mh *MessageHandler) toolCallHandler(ctx context.Context, chatID int64, backend *core.Backend, historyptr *[]llms.MessageContent, toolsList *[]llms.Tool, firstResp *llms.ContentResponse, params core.ScaledParameters, recordTokens bool) (*llms.ContentResponse, error) {
	// Record this response's token usage as the current observation and
	// append at most one synthetic status call, before the assistant
	// message reaches history. Terminal responses and the both-empty
	// regenerate path fall through this too: observed, never injected.
	observeAndInjectStatus(ctx, firstResp)

	// If no tool calls and we have content, return immediately
	if len(firstResp.Choices[0].ToolCalls) == 0 && firstResp.Choices[0].Content != "" {
		log.Debug("No tool calls found in first response")
		return firstResp, nil
	}

	// Add first response to history
	// historyptr = updateMessageHistory(historyptr, firstResp)
	updateMessageHistoryPtr(true, historyptr, firstResp)
	debugMsg := (*historyptr)[len(*historyptr)-1]
	log.WithString("ToolCalls", fmt.Sprintf("%v", firstResp.Choices[0].ToolCalls)).
		Debug("Reasoning in last message in history: ", debugMsg.ReasoningContent)
	// llms.ShowMessageContents(log, (*historyptr)[len(*historyptr)-1:])

	// Execute tool calls from first response
	if len(firstResp.Choices[0].ToolCalls) > 0 {
		if err := mh.executeToolCalls(ctx, firstResp.Choices[0].ToolCalls, historyptr); err != nil {
			log.WithError(err).Error("Failed to execute tool calls")
			// Continue without tool execution - will try to get response from LLM
		}
	}

	llm := backend.GetLLM()
	// Generate final response with tool results included in history.
	// The backend name is resolved once here; recursive self-calls resolve
	// it again in their own frame, which is correct since each frame is a
	// distinct GenerateContent invocation that gets its own latency sample.
	backendName := backend.GetName()
	if backendName == "" {
		backendName = "unknown"
		log.WithString("component", "metrics").
			WithString("backend", backendName).
			Warn("backend name empty; falling back to unknown")
	}
	finalResp, err := trackLLMCall(chatID, backendName, recordTokens, func() (*llms.ContentResponse, error) {
		return llm.GenerateContent(
			ctx,
			*historyptr,
			llms.WithTemperature(params.Temperature),
			llms.WithTools(*toolsList),
			llms.WithThinkingBudget(16384),
			llms.WithPresencePenalty(params.PresencePenalty),
			llms.WithFrequencyPenalty(params.FrequencyPenalty),
			llms.WithTopP(params.TopP),
			llms.WithReturnThinking(true),
			llms.WithThinkingMode(backend.GetThinkingMode()),
			llms.WithInterleaveThinking(true),
		)
	})
	if err != nil {
		log.WithError(err).Error("Error generating final content")
		return nil, fmt.Errorf("failed to generate final content: %w", err)
	}

	// Renew notifier
	// notifier := notifier.GetNotifier()
	// notifier.Notify(chatID)
	// updateMessageHistoryPtr(historyptr, finalResp)

	// If we have more tool calls, execute them recursively
	if len(finalResp.Choices[0].ToolCalls) > 0 {
		log.Debug("More tool calls in final response, recursing...")
		return mh.toolCallHandler(ctx, chatID, backend, historyptr, toolsList, finalResp, params, recordTokens)
	}

	// Terminal response: final answers update the usage view too, but
	// never receive a synthetic call (the tool-call list is empty).
	observeAndInjectStatus(ctx, finalResp)

	log.WithString("finalContent", finalResp.Choices[0].Content).Debug("Generated final response")
	return finalResp, nil
}

// observeAndInjectStatus records the first choice's token usage as the
// current observation for the execution-bound tracker and, when the
// automatic policy allows, appends one synthetic context_status call after
// all model-supplied calls. It runs before the assistant message is
// appended to history and never advances the notification watermark: the
// watermark moves only when the status tool successfully reports, inside
// the tool's own Call.
func observeAndInjectStatus(ctx context.Context, resp *llms.ContentResponse) {
	if resp == nil || len(resp.Choices) == 0 {
		// Failed generation or missing choices: keep the caller's
		// existing handling; no observation, no injection.
		return
	}
	tracker, ok := contextstatus.FromContext(ctx)
	if !ok {
		return
	}
	// Choices holds pointers, so choice aliases the shared response struct
	// and the in-place append below mutates the response itself.
	choice := resp.Choices[0]
	tracker.Observe(choice.GenerationInfo["TotalTokens"])
	if len(choice.ToolCalls) == 0 {
		// Final answers stay final: no model roundtrip is added solely
		// to report utilization.
		return
	}
	names := make([]string, 0, len(choice.ToolCalls))
	for _, tc := range choice.ToolCalls {
		if tc.FunctionCall != nil {
			names = append(names, tc.FunctionCall.Name)
		}
	}
	if !tracker.ShouldInject(names) {
		return
	}
	// One synthetic call after all model-supplied calls. The type field is
	// serialized without omitempty, so an empty type would emit "type":""
	// and providers would reject the replayed call.
	choice.ToolCalls = append(choice.ToolCalls, llms.ToolCall{
		ID:   fmt.Sprintf("call_ctxstatus_%d", time.Now().UnixNano()),
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      contextstatus.ToolName,
			Arguments: "{}",
		},
	})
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
//   - error: Context error if context is cancelled, error if cleanup fails, nil on success
func (mh *MessageHandler) CleanupAccumulation(ctx context.Context, chatID int64) error {
	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithString("operation", "cleanupAccumulation").
		Debug("Starting accumulation cleanup after successful response")

	// Check for context cancellation before proceeding with cleanup
	if ctx.Err() != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(ctx.Err()).
			Debug("Context cancelled, skipping accumulation cleanup")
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
