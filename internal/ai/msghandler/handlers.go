package msghandler

import (
	"context"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/notifier"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/contextcompaction"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/internal/wiki/pipeline"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	parameterscaling "github.com/hornwind/tg-harness/pkg/parameter-scaling"
	"github.com/hornwind/tg-harness/pkg/utils"
	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/prompts"
)

// Compile-time check: Ensure MessageHandler implements AccumulationClearer
var _ tools.AccumulationClearer = (*MessageHandler)(nil)

var (
	log                          = logging.GetLogger()
	handlerStorage               *MessageHandler
	once                         sync.Once
	randSrc                      = rand.New(rand.NewSource(time.Now().UnixNano()))
	compactedContextKey          = "compacted_context"
	pinnedMemoryKey              = "pinned_memory"
	contextLengthKey             = "context_length"
	compactionPercentage         = 82
	autoCompactPercentage        = 75
	autoCompactTriggerPercentage = 55
	persistedSkills              = []string{
		"improved-thinking",
	}
)

type MessageHandler struct {
	storage models.Repository
	// executor for long-liing tools
	toolExecutor *tools.ToolExecutor
	// state manager for request-scoped disposable tools
	stateManager requeststate.RequestStateManager
}

// appendWikiIndexToContext reads the wiki index for a chat and appends it as a
// system_reminder message to the active context bucket. Extracted as a testable
// helper from the PostCompileFunc closure.
func appendWikiIndexToContext(repo models.Repository, chatID int64) {
	cfg := config.GetConfig()
	if cfg == nil || cfg.ChatWiki.WikiDir == "" {
		return
	}

	indexPath := filepath.Join(cfg.ChatWiki.WikiDir, fmt.Sprintf("%d", chatID), "index.md")
	content, err := os.ReadFile(indexPath)
	if err != nil {
		log.WithError(err).WithInt64("chatID", chatID).
			Warn("PostCompileFunc: failed to read wiki index, skipping")
		return
	}

	var text strings.Builder
	text.WriteString(cfg.ChatWiki.IndexPrompt)
	text.WriteByte('\n')
	text.WriteString("## Wiki Index: ")
	text.WriteString(filepath.Join(cfg.ChatWiki.WikiDir, fmt.Sprintf("%d", chatID)))
	text.WriteByte('\n')
	text.Write(content)

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := repo.GetCtxBucket(bucketName)
	if err != nil {
		log.WithError(err).WithInt64("chatID", chatID).
			Warn("PostCompileFunc: failed to get context bucket, skipping")
		return
	}

	msg := models.Message{
		Role:     "system",
		Username: "system_reminder",
		Text:     text.String(),
	}
	if err := ctxBkt.StoreMessages("", []models.Message{msg}); err != nil {
		log.WithError(err).WithInt64("chatID", chatID).
			Warn("PostCompileFunc: failed to store wiki index message")
	}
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
		stateManager := requeststate.NewDefaultRequestStateManager()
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

func (mh *MessageHandler) HandleInternalThinking(ctx context.Context, chatID int64, carriage *models.Carriage) error {
	msgToSave := carriage.Msg
	msgToSave.Role = "system"
	msgsToStore := make([]models.Message, 0, 1)

	if strings.TrimSpace(msgToSave.Text) == "" {
		log.WithString("LLM returned empty response, skipping message creation", msgToSave.Text).Warn()
	} else {
		msgsToStore = append(msgsToStore, *msgToSave)
	}

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return fmt.Errorf("failed to get context bucket %s: %w", bucketName, err)
	}

	if err := ctxBkt.StoreMessages("", msgsToStore); err != nil {
		return fmt.Errorf("failed to store messages: %w", err)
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
	msgsToStore = append(msgsToStore, *carriage.Msg)

	notifier := notifier.GetNotifier()
	notifier.Notify(chatID)

	// Skill injection
	injectAdditionalSkills := make([]string, 0)
	if carriage.MsgType == models.MsgTypeSummary {
		injectAdditionalSkills = append(injectAdditionalSkills, "summary-answering-rules")
	}

	conversationContext, err := mh.buildContext(ctx, chatID, injectAdditionalSkills)
	if err != nil {
		return nil, err
	}

	// Don't forget to add the last message!
	enrichedMsg := carriage.Msg
	enrichedMsg.Instructions = carriage.Msg.Instructions + "\n" + config.GetConfig().ReplyAnswerPrompt
	lastMsg := bboltstor.ModelToLangchain(enrichedMsg)
	conversationContext = append(conversationContext, lastMsg)

	backend, err := core.GetBackendRegistry().GetBackend("default")
	if err != nil {
		return nil, err
	}
	llm := backend.GetLLM()
	if llm == nil {
		return nil, fmt.Errorf("failed to get default backend")
	}
	msgs := ChatMessagesToMessageContents(conversationContext)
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
		log.Warn("failed to calculate scaled parameters, using defaults",
			"error", err,
			"chatID", chatID)
		// Fall back to fixed backend values
		params = core.ScaledParameters{
			Temperature:      float64(backend.GetTemperature()),
			TopP:             float64(backend.GetTopP()),
			FrequencyPenalty: float64(backend.GetFrequencyPenalty()),
			PresencePenalty:  float64(backend.GetPresencePenalty()),
		}
	}

	resp0, err := llm.GenerateContent(
		ctx,
		*historyptr,
		llms.WithTemperature(params.Temperature),
		llms.WithTools(toolsList),
		llms.WithThinkingBudget(16384),
		llms.WithPresencePenalty(params.PresencePenalty),
		llms.WithFrequencyPenalty(params.FrequencyPenalty),
		llms.WithTopP(params.TopP),
		llms.WithReturnThinking(true),
		llms.WithThinkingMode(llms.ThinkingModeHigh),
	)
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
	resp, err := mh.toolCallHandler(ctx, chatID, backend, historyptr, &toolsList, resp0, params)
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

	if (carriage.MsgType == models.MsgTypeReply || carriage.MsgType == models.MsgTypeMention) && carriage.ReplyTo != 0 {
		return &models.Carriage{
			ChatID:    chatID,
			ReplyTo:   carriage.ReplyTo,
			MsgType:   models.MsgTypeReplyResponse,
			Recipient: carriage.Recipient,
			Msg:       msgFromLLM,
		}, nil
	}

	return &models.Carriage{
		ChatID:    chatID,
		MsgType:   models.MsgTypeIntervalResponse,
		Recipient: carriage.Recipient,
		Msg:       msgFromLLM,
	}, nil
}

func (mh *MessageHandler) toolCallHandler(ctx context.Context, chatID int64, backend *core.Backend, historyptr *[]llms.MessageContent, toolsList *[]llms.Tool, firstResp *llms.ContentResponse, params core.ScaledParameters) (*llms.ContentResponse, error) {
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
	// Generate final response with tool results included in history
	finalResp, err := llm.GenerateContent(
		ctx,
		*historyptr,
		llms.WithTemperature(params.Temperature),
		llms.WithTools(*toolsList),
		llms.WithThinkingBudget(16384),
		llms.WithPresencePenalty(params.PresencePenalty),
		llms.WithFrequencyPenalty(params.FrequencyPenalty),
		llms.WithTopP(params.TopP),
		llms.WithReturnThinking(true),
		llms.WithThinkingMode(llms.ThinkingModeHigh),
	)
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
		return mh.toolCallHandler(ctx, chatID, backend, historyptr, toolsList, finalResp, params)
	}

	log.WithString("finalContent", finalResp.Choices[0].Content).Debug("Generated final response")
	return finalResp, nil
}

// extractReasoningContent safely extracts reasoning_content from LLM responses.
//
// This helper function extracts the reasoning content from an AI response during
// the tool calling loop. Each AI response may contain reasoning that must be
// captured and included in subsequent API calls.
//
// Parameters:
//   - resp: The LLM content response to extract reasoning from
//
// Returns:
//   - string: The reasoning content, or empty string if not available
//
// Safety Guarantees:
//   - Returns "" for nil response (no panic)
//   - Returns "" for empty Choices slice (no panic)
//   - Returns empty ReasoningContent field as-is
func extractReasoningContent(resp *llms.ContentResponse) string {
	if resp == nil {
		return ""
	}
	if len(resp.Choices) == 0 {
		return ""
	}
	return resp.Choices[0].ReasoningContent
}

// executeToolCalls executes a list of tool calls and adds their responses to history
func (mh *MessageHandler) executeToolCalls(ctx context.Context, toolCalls []llms.ToolCall, history *[]llms.MessageContent) error {
	if mh.toolExecutor == nil {
		log.Warn("No tool executor available, cannot execute tools")
		return nil
	}

	log.WithInt("toolCallCount", len(toolCalls)).Debug("Executing tool calls")

	for _, toolCall := range toolCalls {
		log.WithString("toolName", toolCall.FunctionCall.Name).
			WithString("toolCallID", toolCall.ID).
			Debug("Executing tool call")

		// Execute the tool - ProcessToolCall now returns different types
		result, err := mh.toolExecutor.ProcessToolCall(ctx, toolCall)
		if err != nil {
			log.WithError(err).
				WithString("toolName", toolCall.FunctionCall.Name).
				Error("Tool execution failed")

			// Add error response to history
			errorResponse := llms.MessageContent{
				Role: llms.ChatMessageTypeTool,
				// ReasoningContent: (*history)[len(*history)-1].ReasoningContent,
				Parts: []llms.ContentPart{
					llms.ToolCallResponse{
						ToolCallID: toolCall.ID,
						Name:       toolCall.FunctionCall.Name,
						Content:    err.Error(),
					},
				},
			}
			*history = append(*history, errorResponse)
			continue
		}

		// Handle different result types from ProcessToolCall
		// Result may be: string (already JSON), []byte (already JSON), or interface{} (needs marshaling)
		var resultJSON []byte
		switch v := result.(type) {
		case string:
			// String result - use directly as JSON
			resultJSON = []byte(v)
		case []byte:
			// []byte result - use directly as JSON
			resultJSON = v
		case nil:
			// Nil result - use empty JSON object
			resultJSON = []byte("{}")
		default:
			// interface{} result - marshal to JSON
			resultJSON, err = json.Marshal(result)
			if err != nil {
				log.WithError(err).
					WithString("toolName", toolCall.FunctionCall.Name).
					Error("Failed to marshal tool result")

				// Add error response to history
				errorResponse := llms.MessageContent{
					Role: llms.ChatMessageTypeTool,
					// ReasoningContent: (*history)[len(*history)-1].ReasoningContent,
					Parts: []llms.ContentPart{
						llms.ToolCallResponse{
							ToolCallID: toolCall.ID,
							Name:       toolCall.FunctionCall.Name,
							Content:    fmt.Sprintf("Failed to marshal tool result: %s", err.Error()),
						},
					},
				}
				*history = append(*history, errorResponse)
				continue
			}
		}

		// Create ToolCallResponse message with JSON string content
		toolResponse := llms.MessageContent{
			Role: llms.ChatMessageTypeTool,
			// ReasoningContent: (*history)[len(*history)-1].ReasoningContent,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{
					ToolCallID: toolCall.ID,
					Name:       toolCall.FunctionCall.Name,
					Content:    string(resultJSON), // Tool result as JSON string
				},
			},
		}

		// Add tool response to history (CRITICAL - This was missing!)
		*history = append(*history, toolResponse)

		log.WithString("toolName", toolCall.FunctionCall.Name).
			WithInt("resultLength", len(string(resultJSON))).
			Debug("Tool executed successfully, result added to history")
	}

	return nil
}

func (mh *MessageHandler) storeContextLength(ctx context.Context, chatID int64, totalTokens int) error {
	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return err
	}
	buf := make([]byte, 8)
	binary.BigEndian.PutUint64(buf, uint64(totalTokens))
	return ctxBkt.Set(contextLengthKey, buf)
}

func (mh *MessageHandler) getStoredContextLength(ctx context.Context, chatID int64) (int, error) {
	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return 0, err
	}
	buf, err := ctxBkt.Get(contextLengthKey)
	if err != nil {
		return 0, err
	}
	if len(buf) < 8 {
		return 0, fmt.Errorf("invalid context length data: expected 8 bytes, got %d", len(buf))
	}
	return int(binary.BigEndian.Uint64(buf)), nil
}

// calculateScaledParameters calculates scaled parameters based on context utilization.
// It centralizes the scaling logic for reuse across handlers.
//
// Parameters:
//   - ctx: Request context
//   - chatID: Chat identifier
//   - backend: AI backend to use for scaling
//
// Returns:
//   - scaledParams: Scaled parameters from backend.GetScaledParameters(utilization)
//   - err: Error if occurred
//
// Logging:
//   - Debug level to avoid spam in production
//   - Includes all scaled values for debugging
//   - Includes utilization percentage in log
func (mh *MessageHandler) calculateScaledParameters(ctx context.Context, chatID int64, backend *core.Backend) (core.ScaledParameters, error) {
	// Get stored token count
	storedTokens, err := mh.getStoredContextLength(ctx, chatID)
	if err != nil {
		log.Warn("failed to get stored tokens",
			"error", err,
			"chatID", chatID)
		return core.ScaledParameters{}, err
	}

	// Get context length from backend (0 means no scaling config)
	contextLength := backend.GetContextLength()
	if contextLength <= 0 {
		log.Warn("backend context length is 0, returning defaults")
		// Return defaults when no context length configured
		return backend.GetScaledParameters(0), nil
	}

	// Calculate utilization using stored tokens and context length
	// The formula: tokens / (contextLength * 0.4) where 0.4 is the 100% utilization
	// and compaction trigger is at 0.4
	utilization := parameterscaling.Ratio(storedTokens, int(float64(contextLength)*0.4))
	scaledParams := backend.GetScaledParameters(utilization)

	log.WithInt("chatID", int(chatID)).
		WithInt("storedTokens", storedTokens).
		WithInt("contextLength", contextLength).
		WithFloat64("utilization", utilization).
		WithFloat64("temperature", scaledParams.Temperature).
		WithFloat64("topP", scaledParams.TopP).
		WithFloat64("frequencyPenalty", scaledParams.FrequencyPenalty).
		WithFloat64("presencePenalty", scaledParams.PresencePenalty).
		Debug("calculated scaled parameters")

	return scaledParams, nil
}

func (mh *MessageHandler) buildContext(ctx context.Context, chatID int64, addSkills []string) ([]llms.ChatMessage, error) {
	ccm := make([]*models.Message, 0, 100)

	bucketName := strconv.FormatInt(chatID, 10)

	mainSystemPromptFilePath := config.GetConfig().MainSystemPromptFilePath
	mainSystemPrompt, err := utils.ReadFile(mainSystemPromptFilePath)
	if err != nil {
		return nil, fmt.Errorf("failed to read mainSystemPrompt file: %w", err)
	}

	// characterName := config.GetConfig().CharacterName

	// Get context from database
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return nil, fmt.Errorf("failed to get context bucket %s: %w", bucketName, err)
	}

	cc, err := ctxBkt.Get(compactedContextKey)
	if err != nil {
		log.Errorf("Error getting compacted context from DB: %v", err)
		// Don't fail pipeline
	}

	pinnedMemory, err := ctxBkt.Get(pinnedMemoryKey)
	if err != nil {
		log.Errorf("Error getting pinned memory from DB: %v", err)
		// Don't fail pipeline
	}

	// Get available agents metadata (FR-10)
	agentMeta := agents.GetLoader().GetMeta()
	availableAgents := agents.FormatAgentsMetadata(agentMeta)

	// Log agent names only (without descriptions)
	agentNames := make([]string, len(agentMeta))
	for i, meta := range agentMeta {
		agentNames[i] = meta.Name
	}
	log.WithString("agents", strings.Join(agentNames, ", ")).Debug("Available agents")

	firstSystemMsg, err := PrepareSystemPromptMsg(mainSystemPrompt, string(cc), string(pinnedMemory), "", availableAgents, "")

	ccm = append(ccm, firstSystemMsg)

	// Add example dialog from global config
	dialodueStarter := config.GetConfig().ExampleDialogue
	if len(dialodueStarter) > 0 {
		for _, v := range dialodueStarter {
			ccm = append(ccm, &v)
		}
	}

	contextFromDB, err := ctxBkt.GetCurrentContext("")
	if err != nil {
		log.Errorf("Error getting context from DB: %v", err)
		return nil, fmt.Errorf("failed to get current context: %w", err)
	}

	if len(contextFromDB) == 0 {
		log.Debug("Context from DB is empty, using system prompt only")
		// return bboltstor.ModelToLangchainBatch(ccm), nil
		addSkills = append(addSkills, persistedSkills...)
	}

	// Add context messages from database
	ccm = append(ccm, contextFromDB...)

	loader := skills.GetLoader()

	// Inject additional skills from addSkills
	if len(addSkills) > 0 {
		injectedCount := 0
		for _, skillName := range addSkills {
			skill, err := loader.GetSkill(skillName)
			if err != nil {
				log.WithError(err).
					WithString("skillName", skillName).
					Warn("failed to load additional skill for context injection, skipping")
				continue
			}

			// Inject as system message with skill content
			skillMsg := &models.Message{
				ID:   0,
				Role: "system",
				Text: fmt.Sprintf("<loaded_skill name=\"%s\">\n%s\n</loaded_skill>", skillName, skill.Content),
			}
			ccm = append(ccm, skillMsg)
			injectedCount++
		}
		if injectedCount > 0 {
			log.WithInt("count", injectedCount).Debug("injected additional skills into context")
		}
	}

	return bboltstor.ModelToLangchainBatch(ccm), nil
}

// createEnhancedReplyMessage creates a new message with AI-generated context injected into the instructions field.
//
// This function implements the context injection pattern where accumulated conversation context
// is provided to the AI alongside the original message. The context is injected via the
// Instructions field, allowing the AI to understand the broader conversation history when
// generating a response.
//
// Parameters:
//   - originalMsg: The original user message that triggered the reply
//   - summary: AI-generated summary of accumulated conversation context
//
// Returns:
//   - *models.Message: Enhanced message with context in Instructions field
//   - error: Error if original message is nil
//
// Context Injection Strategy:
// The function uses a structured format: "Context: <summary>\n\nOriginal message: <text>"
// This provides clear separation between accumulated context and the immediate message,
// enabling the AI to distinguish between historical context and current input.
//
// Error Handling:
// - Returns original message unchanged if summary is empty (no-op case)
// - Returns error if original message is nil (invalid input case)
func (mh *MessageHandler) createEnhancedReplyMessage(originalMsg *models.Message, summary string) (*models.Message, error) {
	if originalMsg == nil {
		return nil, fmt.Errorf("original message cannot be nil")
	}

	// Handle empty summary case - no context to inject, return original message
	// This is a graceful no-op that maintains the original flow when no context is available
	if summary == "" {
		log.Warn("Empty summary provided for context injection")
		return originalMsg, nil
	}

	// Create enhanced instructions with structured context and original message
	// The two-section format helps AI distinguish between historical context and current input
	enhancedInstructions := fmt.Sprintf("Context: %s\n\nOriginal message: %s", summary, originalMsg.Text)

	// Create new message preserving all original fields while adding context via Instructions
	// The Instructions field is used as the context injection mechanism
	enhancedMsg := models.NewMessage(
		false,
		originalMsg.ID,         // Preserve original message ID
		originalMsg.Username,   // Preserve original username
		originalMsg.Role,       // Preserve original role (typically "user")
		originalMsg.Text,       // Preserve original message text
		enhancedInstructions,   // Inject context via Instructions field
		originalMsg.RelatedMsg, // Preserve related message references
	)

	// add timestamp from original message
	enhancedMsg.Timestamp = originalMsg.Timestamp

	// Log context injection for debugging and monitoring
	log.WithString("username", originalMsg.Username).
		WithInt("summaryLength", len(summary)).
		WithInt("originalTextLength", len(originalMsg.Text)).
		Debug("Created enhanced reply message with context injection")

	return enhancedMsg, nil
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

// summarizeMessages generates AI-powered summaries of accumulated conversation messages.
//
// This function implements the summarization phase of the reply message workflow. It takes
// accumulated messages from the conversation, concatenates them with user context, and uses
// an AI backend with tool support to generate a concise summary that can be injected into
// the reply message.
//
// Parameters:
//   - ctx: Context for operation cancellation and timeout handling
//   - chatID: Unique identifier for the chat (used for logging)
//   - accumulated: Slice of accumulated messages to be summarized
//
// Returns:
//   - string: AI-generated summary of the conversation
//   - error: Error if AI backend is unavailable or summarization fails
//
// Summarization Strategy:
// 1. Build temporary history with system prompt from SummarizationPrompt config
// 2. Build conversation data using strings.Builder for efficient concatenation
// 3. Pass the built conversation data as the next user message
// 4. Use GenerateContent with tools (same pattern as HandleImmediateResponse)
// 5. Handle tool calls if present in the response
//
// Performance Considerations:
// - Uses strings.Builder for efficient concatenation of multiple messages
// - Supports tool calling during summarization for enhanced context understanding
// - Should be called with appropriate timeout context to prevent hanging
func (mh *MessageHandler) summarizeMessages(ctx context.Context, chatID int64, prompt string, accumulated []*models.Message) (string, error) {
	if len(accumulated) == 0 {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Debug("No messages to summarize")
		return "", nil
	}
	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithString("operation", "summarizeMessages").
		Debug("Starting message summarization")

	// Retrieve the summarization AI backend from the global registry
	backend, err := core.GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeSummarization)
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to get summarization AI backend")
		return "", fmt.Errorf("failed to get AI backend: %w", err)
	}
	llm := backend.GetLLM()
	if llm == nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Error("AI backend is nil")
		return "", fmt.Errorf("AI backend is nil")
	}

	// Build temporary history with system prompt from config
	// summarizationPrompt := config.GetConfig().SummarizationPrompt
	msgs := []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{
				llms.TextPart(prompt),
			},
		},
	}

	// Efficiently concatenate message texts with usernames for context preservation
	// Using strings.Builder for optimal performance with multiple concatenations
	var builder strings.Builder
	for _, msg := range accumulated {
		builder.WriteString(fmt.Sprintf("%s\n", msg.StringForSummarization()))
	}
	conversationText := builder.String()

	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithInt("messageCount", len(accumulated)).
		Debug("Concatenated messages for summarization")

	// Add the conversation as a user message
	msgs = append(msgs, llms.MessageContent{
		Role: llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{
			llms.TextPart(conversationText),
		},
	})

	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithString("operation", "summarizeMessages").
		Debug("Built message history for summarization")

	// Get tools from tool executor (only thinking tools for summarization)
	var toolsList []llms.Tool
	if mh.toolExecutor != nil {
		toolsList = mh.toolExecutor.GetToolSchemas()
		log.WithInt("toolsCount", len(toolsList)).Debug("Loaded thinking tools from executor for summarization")
	} else {
		toolsList = make([]llms.Tool, 0)
		log.Warn("No tool executor available for summarization, using empty tool list")
	}

	// Generate summary using GenerateContent with tools
	resp0, err := llm.GenerateContent(
		ctx,
		msgs,
		llms.WithTemperature(
			float64(backend.GetTemperature())),
		llms.WithTools(toolsList),
		llms.WithThinkingBudget(65536),
		llms.WithReturnThinking(true),
		llms.WithThinkingMode(llms.ThinkingModeHigh),
	)
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to generate AI summary")
		return "", fmt.Errorf("failed to generate summary: %w", err)
	}

	// Handle tool calls if present (same pattern as HandleImmediateResponse)
	historyptr := &msgs
	// Use fixed backend parameters for summarization (not context-scaled)
	summarizationParams := core.ScaledParameters{
		Temperature:      float64(backend.GetTemperature()),
		TopP:             float64(backend.GetTopP()),
		FrequencyPenalty: float64(backend.GetFrequencyPenalty()),
		PresencePenalty:  float64(backend.GetPresencePenalty()),
	}
	resp, err := mh.toolCallHandler(ctx, chatID, backend, historyptr, &toolsList, resp0, summarizationParams)
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Summarization toolCallHandler failed")
		return "", fmt.Errorf("process failed in toolCallHandler during summarization: %w", err)
	}

	// Extract the summary content
	summary := resp.Choices[0].Content
	if strings.TrimSpace(summary) == "" {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Warn("LLM returned empty summary during summarization")
		return "", fmt.Errorf("LLM returned empty summary")
	}

	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithInt("summaryLength", len(summary)).
		Debug("Generated AI summary")
	return summary, nil
}

// HandleReplyResponse processes reply messages with AI-powered context injection and summarization.
//
// This function implements the core reply message workflow that enhances AI responses by
// providing accumulated conversation context. The workflow consists of four main phases:
// 1) Accumulation Retrieval - fetch accumulated messages from storage
// 2) AI Summarization - generate concise summary of accumulated context
// 3) Context Injection - inject summary into the message via Instructions field
// 4) Response Generation - delegate to immediate response handler with enhanced context
// 5) Cleanup - clear accumulated messages to prevent memory buildup
//
// Parameters:
//   - ctx: Context for operation cancellation and timeout handling
//   - chatID: Unique identifier for the chat
//   - carriage: Message carriage containing the original reply message
//
// Returns:
//   - *models.Carriage: Enhanced response carriage with AI-generated reply
//   - error: Error if response generation fails (after fallback attempts)
//
// Graceful Fallback Strategy:
// The function implements multiple fallback mechanisms to ensure reliability:
// - Storage failures fall back to immediate response (no context)
// - Empty accumulation falls back to immediate response (no context needed)
// - Summarization failures fall back to immediate response (use original message)
// - Context injection failures fall back to immediate response (use original message)
//
// Performance Considerations:
// - Uses 120-second timeout for AI operations to prevent hanging
// - All cleanup operations are non-blocking and error-tolerant
// - Context injection preserves original message metadata and structure
func (mh *MessageHandler) HandleReplyResponse(ctx context.Context, chatID int64, carriage *models.Carriage) (*models.Carriage, error) {
	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithString("operation", "HandleReplyResponse").
		Info("Processing reply response")

	notifier := notifier.GetNotifier()
	notifier.Notify(chatID)
	// Phase 1: Timeout Setup - Create timeout context for AI operations
	// This ensures the entire workflow completes within reasonable time
	ctxWithTimeout, cancel := context.WithTimeout(ctx, 480*time.Second)
	defer cancel()

	// Phase 2: Storage Access - Get context bucket for this chat
	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to get context bucket, falling back to immediate response")
		// Fallback: Handle message without context injection
		return mh.HandleImmediateResponse(ctx, chatID, carriage)
	}

	// Validate context bucket before attempting operations
	if ctxBkt == nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Error("Context bucket is nil, falling back to immediate response")
		// Fallback: Handle message without context injection
		return mh.HandleImmediateResponse(ctx, chatID, carriage)
	}

	// Phase 3: Accumulation Retrieval - Get accumulated messages for summarization
	accumulated, err := ctxBkt.GetCurrentContext("accumulation")
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to get accumulation context, falling back to immediate response")
		// Fallback: Handle message without accumulated context
		return mh.HandleImmediateResponse(ctx, chatID, carriage)
	}

	// Handle empty accumulation gracefully - no context available to inject
	if len(accumulated) == 0 {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Debug("Accumulation context empty, falling back to immediate response")
		// Fallback: Handle message directly (no context needed)
		return mh.HandleImmediateResponse(ctx, chatID, carriage)
	}

	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithInt("accumulatedCount", len(accumulated)).
		Debug("Starting summarization process")

	// Phase 4: Context Processing - Generate summary of accumulated context
	// Optimization: For small accumulations (< 5 messages), build summary directly
	// to avoid costly AI summarization. For larger accumulations, use AI summarization.
	var summary string
	if len(accumulated) < 5 {
		// Fast path: Build summary directly for small accumulations
		var builder strings.Builder
		for _, msg := range accumulated {
			builder.WriteString(fmt.Sprintf("%s\n", msg.StringForSummarization()))
		}
		summary = builder.String()
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithInt("accumulatedCount", len(accumulated)).
			Debug("Using direct message concatenation (small accumulation)")
	} else {
		// Slow path: Use AI summarization for larger accumulations
		summarizationPrompt := config.GetConfig().SummarizationPrompt
		summary, err = mh.summarizeMessages(ctxWithTimeout, chatID, summarizationPrompt, accumulated)
		if err != nil {
			log.WithString("chatID", strconv.FormatInt(chatID, 10)).
				WithError(err).
				Warn("Summarization failed, falling back to immediate response")
			// Fallback: Handle message without AI-generated summary
			return mh.HandleImmediateResponse(ctx, chatID, carriage)
		}
	}

	// Cleanup - Clear accumulation to prevent memory buildup
	// This is non-critical and should not affect the response
	mh.CleanupAccumulation(ctx, chatID)

	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithInt("summaryLength", len(summary)).
		Debug("Successfully generated summary for context injection")

	// Phase 5: Context Injection - Create enhanced message with injected context
	enhancedMsg, err := mh.createEnhancedReplyMessage(carriage.Msg, summary)
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to create enhanced reply message, falling back to immediate response")
		// Fallback: Handle message with original message (no context injection)
		return mh.HandleImmediateResponse(ctx, chatID, carriage)
	}

	// Create enhanced carriage preserving all original metadata
	// This ensures message routing and delivery remain intact
	enhancedCarriage := &models.Carriage{
		ReplyTo:   carriage.ReplyTo,
		MsgType:   models.MsgTypeReply,
		ChatID:    carriage.ChatID,    // Preserve chat identifier
		Recipient: carriage.Recipient, // Preserve delivery target
		Msg:       enhancedMsg,        // Use enhanced message with context
	}

	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		Info("Calling HandleImmediateResponse with context injection")

	// Phase 6: Response Generation - Delegate to existing immediate response handler
	// This reuses the established AI processing pipeline with the enhanced message
	answerCarriage, err := mh.HandleImmediateResponse(ctx, chatID, enhancedCarriage)
	if err != nil {
		// This is a critical failure - even immediate response failed
		return nil, err
	}

	return answerCarriage, nil
}

// ChatMessagesToMessageContents converts []llms.ChatMessage to []llms.MessageContent
func ChatMessagesToMessageContents(messages []llms.ChatMessage) []llms.MessageContent {
	if messages == nil {
		log.Error("Cannot convert nil ChatMessage slice to MessageContent")
		return nil
	}

	messageContents := make([]llms.MessageContent, 0, len(messages))

	for _, msg := range messages {
		if msg == nil {
			log.Warn("Skipping nil ChatMessage in MessageContent conversion")
			continue
		}

		msgType := msg.GetType()

		// Handle AI messages with tool calls
		if aiMsg, ok := msg.(llms.AIChatMessage); ok && len(aiMsg.ToolCalls) > 0 {
			parts := []llms.ContentPart{}
			if aiMsg.Content != "" {
				parts = append(parts, llms.TextPart(aiMsg.Content))
			}
			for _, tc := range aiMsg.ToolCalls {
				parts = append(parts, tc)
			}
			mc := llms.MessageContent{
				Role:  msgType,
				Parts: parts,
			}
			if aiMsg.ReasoningContent != "" {
				mc.ReasoningContent = aiMsg.ReasoningContent
			}
			messageContents = append(messageContents, mc)
			continue
		}

		// Handle AI messages without tool calls (may still have ReasoningContent)
		if aiMsg, ok := msg.(llms.AIChatMessage); ok {
			mc := llms.MessageContent{
				Role:  msgType,
				Parts: []llms.ContentPart{llms.TextPart(aiMsg.Content)},
			}
			if aiMsg.ReasoningContent != "" {
				mc.ReasoningContent = aiMsg.ReasoningContent
			}
			messageContents = append(messageContents, mc)
			continue
		}

		// Handle tool messages with stored ID
		if toolMsg, ok := msg.(llms.ToolChatMessage); ok {
			mc := llms.MessageContent{
				Role: msgType,
				Parts: []llms.ContentPart{
					llms.ToolCallResponse{
						ToolCallID: toolMsg.ID,
						Content:    toolMsg.Content,
					},
				},
			}
			messageContents = append(messageContents, mc)
			continue
		}

		// Handle function messages (existing behavior)
		if msgType == llms.ChatMessageTypeFunction {
			messageContent := llms.MessageContent{
				Role: msgType,
				Parts: []llms.ContentPart{
					llms.ToolCallResponse{
						ToolCallID: RandStringBytesMaskImprSrc(8),
						Content:    msg.GetContent(),
					},
				},
			}
			messageContents = append(messageContents, messageContent)
			continue
		}

		// Default: text-only conversion
		content := msg.GetContent()
		if content == "" {
			log.Debugf("Converting message with empty content - type: %s", string(msgType))
		}
		messageContent := llms.MessageContent{
			Role:  msgType,
			Parts: []llms.ContentPart{llms.TextPart(content)},
		}
		messageContents = append(messageContents, messageContent)
	}

	log.Debugf("Batch converted ChatMessages to MessageContents - inputCount: %d, outputCount: %d",
		len(messages), len(messageContents))

	return messageContents
}

// returns the length of the message in words
func messageWords(msg string) int {
	return len(strings.Fields(msg))
}

func (mh *MessageHandler) HandleAccumulationResponse(ctx context.Context, chatID int64) (*models.Carriage, error) {
	bucketName := strconv.FormatInt(chatID, 10)
	notifier := notifier.GetNotifier()
	notifier.Notify(chatID)
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return nil, err
	}
	// Validate context bucket before attempting operations
	if ctxBkt == nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Error("Context bucket is nil")
		return nil, err
	}
	accumulated, err := ctxBkt.GetCurrentContext("accumulation")
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to get accumulation context")
		return nil, err
	}

	// Handle empty accumulation gracefully - no context available to inject
	if len(accumulated) == 0 {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Warn("Accumulation context empty")
		return nil, nil
	}
	mh.CleanupAccumulation(ctx, chatID)

	// Generate concise summary of accumulated context
	summarizationPrompt := config.GetConfig().SummarizationPrompt
	summary, err := mh.summarizeMessages(ctx, chatID, summarizationPrompt, accumulated)
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Warn("Summarization failed")
		return nil, err
	}

	sumCarriage := &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeSummary,
		Msg:     models.NewMessage(true, 0, "", "user", summary, config.GetConfig().CooldownAnswerPrompt, ""),
	}

	return mh.HandleImmediateResponse(ctx, chatID, sumCarriage)
}

// updateMessageHistory updates the message history with the assistant's
// response and requested tool calls.
func updateMessageHistory(messageHistory []llms.MessageContent, resp *llms.ContentResponse) []llms.MessageContent {
	respchoice := resp.Choices[0]
	parts := make([]string, 0, 1)
	if respchoice.Content != "" {
		parts = append(parts, respchoice.Content)
	}

	assistantResponse := llms.TextParts(llms.ChatMessageTypeAI, parts...)
	for _, tc := range respchoice.ToolCalls {
		assistantResponse.Parts = append(assistantResponse.Parts, tc)
	}
	return append(messageHistory, assistantResponse)
}

func updateMessageHistoryPtr(addReasonong bool, messageHistory *[]llms.MessageContent, resp *llms.ContentResponse) {
	respchoice := resp.Choices[0]
	parts := make([]string, 0, 1)
	if respchoice.Content != "" {
		parts = append(parts, respchoice.Content)
	}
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

func (mh *MessageHandler) parseCurrentContextLength(generationInfo map[string]any) int {
	var totalTokens int
	if tt, ok := generationInfo["TotalTokens"]; ok {
		switch i := tt.(type) {
		case int:
			totalTokens = i
		case int32:
			totalTokens = int(i)
		case int64:
			totalTokens = int(i)
		}
	}
	return totalTokens
}

func (mh *MessageHandler) checkContextLength(ctx context.Context, chatID int64, generationInfo map[string]any) error {
	for k, v := range generationInfo {
		log.WithString("key", k).
			WithAny("value", v).
			Debug("Generation info")
	}
	totalTokens := mh.parseCurrentContextLength(generationInfo)

	conversationBackend, err := core.GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeChat)
	if err != nil {
		return err
	}
	maxContextLength := conversationBackend.GetContextLength()
	contextSumTriggerAt := maxContextLength * autoCompactTriggerPercentage / 100
	if totalTokens > contextSumTriggerAt {
		// Compact context
		log.SugaredLogger.Infof("Trigger context compaction at %d", contextSumTriggerAt)
		return mh.contextCompaction(ctx, chatID, autoCompactPercentage)
	}

	return nil
}

// filterToolCallMessages removes tool role messages and messages with tool calls
// from the slice. Used before summarization to avoid sending incomplete tool call
// sequences to the LLM.
func filterToolCallMessages(messages []*models.Message) []*models.Message {
	var filtered []*models.Message
	for _, msg := range messages {
		if msg.Role == "tool" {
			continue
		}
		if len(msg.ToolCalls) > 0 {
			continue
		}
		filtered = append(filtered, msg)
	}
	return filtered
}

// trimLeadingToolResponses removes leading tool-role messages from the slice.
// This prevents orphaned tool responses at the start of compacted context,
// which would cause LLM API errors (tool response without preceding tool_calls).
func trimLeadingToolResponses(messages []*models.Message) []*models.Message {
	for i, msg := range messages {
		if msg.Role != "tool" {
			return messages[i:]
		}
	}
	return []*models.Message{}
}

func (mh *MessageHandler) contextCompaction(ctx context.Context, chatID int64, percentage int) error {
	if percentage <= 0 {
		return fmt.Errorf("percentage cannot be zero or negative")
	}
	bucketName := strconv.FormatInt(chatID, 10)
	// Get context from database
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return fmt.Errorf("failed to get context bucket %s: %w", bucketName, err)
	}

	prevCompactedContext, err := ctxBkt.Get(compactedContextKey)
	if err != nil {
		log.Errorf("Error getting compacted context from DB: %v", err)
	}

	contextFromDB, err := ctxBkt.GetCurrentContext("")
	if err != nil {
		log.Errorf("Error getting context from DB: %v", err)
		return fmt.Errorf("failed to get current context: %w", err)
	}

	if len(contextFromDB) == 0 {
		log.Debug("Context from DB is empty, using system prompt only")
		return nil
	}

	currentContext := make([]*models.Message, 0, len(contextFromDB)+1)

	if len(prevCompactedContext) > 0 { // append previous compacted context to current context
		currentContext = append(currentContext, &models.Message{
			ID:       1,
			Role:     "user",
			Username: "previous_compacted_context",
			Text:     string(prevCompactedContext),
		})
	}

	currentContext = append(currentContext, contextFromDB...)

	compactionCount := len(currentContext) * percentage / 100
	compactionContext := currentContext[:compactionCount]
	contextTail := currentContext[compactionCount:]
	contextTail = trimLeadingToolResponses(contextTail)

	// Filter tool call messages from compactionContext before summarization.
	// compactionContext = filterToolCallMessages(compactionContext)

	var summarizedText string
	if len(compactionContext) == 0 {
		log.Debug("Compaction context empty after tool call filtering, skipping summarization")
		summarizedText = ""
	} else {
		compactionPrompt := config.GetConfig().ContextCompactionPrompt
		var err error
		summarizedText, err = mh.summarizeMessages(ctx, chatID, compactionPrompt, compactionContext)
		if err != nil {
			log.Errorf("Error summarizing messages: %v", err)
			return fmt.Errorf("failed to summarize messages: %w", err)
		}
	}

	// Store compacted context (always written, even when empty, to clear stale data)
	ctxBkt.Set(compactedContextKey, []byte(summarizedText))

	// Reload skills from disk to pick up any file changes before building new context
	if err := skills.GetLoader().Scan(); err != nil {
		log.WithError(err).Warn("failed to reload skills during context compaction")
		// Non-fatal: continue with compaction
	}

	newContext := make([]*models.Message, 0, len(contextTail)+2)
	// Start new context from summarized part
	// newContext = append(newContext, summarized)
	newContext = append(newContext, contextTail...)

	// Prepend skills system_reminder to new context
	skillMeta := skills.GetLoader().GetMeta()
	if len(skillMeta) > 0 {
		skillsList := skills.FormatSkillsMetadata(skillMeta)
		if rendered, err := skills.RenderSkillsReminder(skills.GetLoader().SkillsDir, skillsList); err != nil {
			log.WithError(err).Warn("failed to render skills system_reminder, skipping")
		} else {
			skillsMsg := &models.Message{
				Role:     "system",
				Username: "system_reminder",
				Text:     rendered,
			}
			newContext = append([]*models.Message{skillsMsg}, newContext...)
		}
	}

	// Skills injected once per fresh context (after compaction), replacing the former
	// per-turn buildContext injection to avoid re-sending skill content on every message.
	injectedCount := 0
	for _, skillName := range persistedSkills {
		// Skip if the skill is already present in the fresh context (prevents
		// duplicates when a prior injection survived into the kept tail).
		marker := fmt.Sprintf("<loaded_skill name=\"%s\">", skillName)
		alreadyPresent := false
		for _, m := range newContext {
			if m != nil && strings.Contains(m.Text, marker) {
				alreadyPresent = true
				break
			}
		}
		if alreadyPresent {
			continue
		}

		skill, err := skills.GetLoader().GetSkill(skillName)
		if err != nil {
			log.WithError(err).
				WithString("skillName", skillName).
				Warn("failed to load skill for context compaction, skipping")
			continue
		}

		newContext = append(newContext, &models.Message{
			ID:   0,
			Role: "system",
			Text: fmt.Sprintf("<loaded_skill name=\"%s\">\n%s\n</loaded_skill>", skillName, skill.Content),
		})
		injectedCount++
	}
	if injectedCount > 0 {
		log.WithInt("count", injectedCount).
			WithInt64("chatID", chatID).
			Debug("injected skills into fresh context after compaction")
	}

	ctxBkt.StoreAndSwitchContext("", newContext)

	// Archive uses original unfiltered head - tool call messages preserved for debugging.
	mh.archiveContextMessages(chatID, currentContext[:compactionCount])

	// Reset stored tokens to baseline (system prompt estimate)
	// This ensures next request uses appropriate default parameters
	if err := mh.storeContextLength(ctx, chatID, 512); err != nil {
		log.Warn("failed to reset context length after compaction",
			"error", err,
			"chatID", chatID)
		// Don't fail the compaction - token reset is non-critical
	} else {
		log.Debug("context length reset after compaction",
			"chatID", chatID,
			"resetTokens", 512)
	}

	// Clear loaded skills during context rotation
	// This ensures fresh skill loading after compaction
	if err := ctxBkt.Set("loaded_skills", nil); err != nil {
		log.WithError(err).
			WithInt64("chatID", chatID).
			Warn("failed to clear loaded_skills during compaction")
		// Non-fatal: continue with compaction
	} else {
		log.WithInt64("chatID", chatID).Debug("cleared loaded_skills during context compaction")
	}

	// Reload agents during compaction (FR-9)
	if err := agents.GetLoader().Scan(); err != nil {
		log.WithError(err).Warn("failed to reload agents during context compaction")
		// Non-fatal: continue with compaction
	}

	// Trigger wiki pipeline (async, fire-and-forget)
	if cfg := config.GetConfig(); cfg != nil && cfg.ChatWiki.Enabled && cfg.ChatWiki.AutoCompile {
		log.WithInt64("chatID", chatID).Debug("triggering wiki pipeline (async, fire-and-forget)")
		go pipeline.Get().TriggerWikiPipeline(chatID)
	}

	return nil
}

func (mh *MessageHandler) archiveContextMessages(chatID int64, messages []*models.Message) {
	if len(messages) == 0 {
		return
	}

	dir := fmt.Sprintf("./archive/context_%d", chatID)
	if err := os.MkdirAll(dir, 0755); err != nil {
		log.WithError(err).WithInt64("chatID", chatID).Warn("failed to create context archive directory")
		return
	}

	fileName := fmt.Sprintf("%s_%d.jsonl", time.Now().Format("2006-01-02-150405"), chatID)
	path := filepath.Join(dir, fileName)

	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		log.WithError(err).WithString("path", path).Warn("failed to open context archive file")
		return
	}
	defer f.Close()

	encoder := json.NewEncoder(f)
	for _, msg := range messages {
		if err := encoder.Encode(msg); err != nil {
			log.WithError(err).Warn("failed to encode message to context archive")
		}
	}

	if err := f.Sync(); err != nil {
		log.WithError(err).WithString("path", path).Warn("failed to sync context archive file")
		return
	}

	log.WithString("path", path).
		WithInt("messages", len(messages)).
		WithInt64("chatID", chatID).
		Info("context archived after compaction")
}

// CompactContextWithInstructions performs context compaction with custom summarization instructions.
//
// This method implements the context compaction tool functionality, allowing the AI to proactively
// request conversation context reduction when it grows too large. The compaction uses a fixed 75%
// percentage (same as auto-compaction) and accepts custom instructions for the summarization process.
//
// The instructions parameter allows the AI to specify what aspects of the conversation to focus on
// during summarization (e.g., "preserve technical decisions", "focus on action items", "keep API details").
//
// Parameters:
//   - ctx: Context for operation cancellation and timeout handling
//   - chatID: Unique identifier for the chat whose context should be compacted
//   - instructions: Custom instructions for the summarization process
//
// Returns:
//   - error: Error if context bucket access, summarization, or storage fails
//
// Compaction Strategy:
// 1. Retrieve current context from database
// 2. Handle empty context gracefully (returns nil, no error)
// 3. Calculate compaction count: 75% of context length
// 4. Summarize the first 75% with custom instructions
// 5. Create new context: [summary] + [remaining 25%]
// 6. Persist via StoreAndSwitchContext
//
// Error Handling:
// - Empty context returns nil (graceful no-op)
// - Storage failures return wrapped error
// - Summarization failures return wrapped error
func (mh *MessageHandler) CompactContextWithPinnedMemory(
	ctx context.Context,
	chatID int64,
	memory string,
) error {
	bucketName := strconv.FormatInt(chatID, 10)

	// Get context from database
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return fmt.Errorf("failed to get context bucket %s: %w", bucketName, err)
	}

	contextFromDB, err := ctxBkt.GetCurrentContext("")
	if err != nil {
		return fmt.Errorf("failed to get current context: %w", err)
	}

	if len(contextFromDB) == 0 {
		log.WithInt64("chatID", chatID).
			Debug("Context from DB is empty, nothing to compact")
		return nil
	}

	if err := ctxBkt.Set(pinnedMemoryKey, []byte(memory)); err != nil {
		return fmt.Errorf("failed to set pinned memory: %w", err)
	}

	if err := mh.contextCompaction(ctx, chatID, compactionPercentage); err != nil {
		return fmt.Errorf("failed to compact context: %w", err)
	}

	log.WithInt64("chatID", chatID).
		WithInt("originalCount", len(contextFromDB)).
		// WithInt("compactedCount", compactionCount).
		// WithInt("newCount", len(newContext)).
		WithString("memory", memory).
		Info("context compacted with pinned memory")

	return nil
}

// summarizeMessagesWithInstructions summarizes messages with custom instructions.
//
// This helper method wraps the existing summarizeMessages functionality, integrating custom
// instructions into the summarization process. The instructions are appended to the system
// prompt to guide the AI's summarization focus (e.g., "preserve technical decisions",
// "focus on action items", "keep API details").
//
// Parameters:
//   - ctx: Context for operation cancellation and timeout handling
//   - chatID: Unique identifier for the chat (used for logging and backend selection)
//   - messages: Slice of messages to be summarized
//   - instructions: Custom instructions for the summarization process
//
// Returns:
//   - string: AI-generated summary of the messages
//   - error: Error if backend retrieval, summarization, or tool execution fails
//
// Implementation Strategy:
// The method creates a modified system prompt by appending the instructions to the base
// summarization prompt. This allows the AI to use the instructions during the summarization
// process rather than just prepending them to the result.
func (mh *MessageHandler) summarizeMessagesWithInstructions(
	ctx context.Context,
	chatID int64,
	messages []*models.Message,
	instructions string,
) (string, error) {
	if len(messages) == 0 {
		log.WithInt64("chatID", chatID).
			Debug("No messages to summarize with instructions")
		return "", nil
	}

	log.WithInt64("chatID", chatID).
		WithString("operation", "summarizeMessagesWithInstructions").
		WithString("instructions", instructions).
		Debug("Starting message summarization with instructions")

	// Retrieve the summarization AI backend from the global registry
	backend, err := core.GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeSummarization)
	if err != nil {
		log.WithInt64("chatID", chatID).
			WithError(err).
			Error("Failed to get summarization AI backend")
		return "", fmt.Errorf("failed to get AI backend: %w", err)
	}
	llm := backend.GetLLM()
	if llm == nil {
		log.WithInt64("chatID", chatID).
			Error("AI backend is nil")
		return "", fmt.Errorf("AI backend is nil")
	}

	// Build modified system prompt with instructions
	baseSummarizationPrompt := config.GetConfig().SummarizationPrompt
	modifiedPrompt := baseSummarizationPrompt
	if instructions != "" {
		modifiedPrompt = fmt.Sprintf("%s\n\nAdditional Instructions: %s", baseSummarizationPrompt, instructions)
	}

	msgs := []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{
				llms.TextPart(modifiedPrompt),
			},
		},
	}

	// Efficiently concatenate message texts with usernames for context preservation
	var builder strings.Builder
	for _, msg := range messages {
		builder.WriteString(fmt.Sprintf("%s\n", msg.StringForSummarization()))
	}
	conversationText := builder.String()

	log.WithInt64("chatID", chatID).
		WithInt("messageCount", len(messages)).
		Debug("Concatenated messages for summarization with instructions")

	// Add the conversation as a user message
	msgs = append(msgs, llms.MessageContent{
		Role: llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{
			llms.TextPart(conversationText),
		},
	})

	// Get tools from tool executor (only thinking tools for summarization)
	var toolsList []llms.Tool
	if mh.toolExecutor != nil {
		toolsList = mh.toolExecutor.GetToolSchemas()
		log.WithInt("toolsCount", len(toolsList)).Debug("Loaded thinking tools from executor for summarization with instructions")
	} else {
		toolsList = make([]llms.Tool, 0)
		log.Warn("No tool executor available for summarization, using empty tool list")
	}

	// Generate summary using GenerateContent with tools
	resp0, err := llm.GenerateContent(
		ctx,
		msgs,
		llms.WithTemperature(
			float64(backend.GetTemperature())),
		llms.WithTools(toolsList),
		llms.WithThinkingBudget(65536),
		llms.WithReturnThinking(true),
		llms.WithThinkingMode(llms.ThinkingModeHigh),
	)
	if err != nil {
		log.WithInt64("chatID", chatID).
			WithError(err).
			Error("Failed to generate AI summary with instructions")
		return "", fmt.Errorf("failed to generate summary: %w", err)
	}

	// Handle tool calls if present
	historyptr := &msgs
	// Use fixed backend parameters for summarization (not context-scaled)
	summarizationParams := core.ScaledParameters{
		Temperature:      float64(backend.GetTemperature()),
		TopP:             float64(backend.GetTopP()),
		FrequencyPenalty: float64(backend.GetFrequencyPenalty()),
		PresencePenalty:  float64(backend.GetPresencePenalty()),
	}
	resp, err := mh.toolCallHandler(ctx, chatID, backend, historyptr, &toolsList, resp0, summarizationParams)
	if err != nil {
		log.WithInt64("chatID", chatID).
			WithError(err).
			Error("Summarization toolCallHandler failed with instructions")
		return "", fmt.Errorf("process failed in toolCallHandler during summarization: %w", err)
	}

	// Extract the summary content
	summary := resp.Choices[0].Content
	if strings.TrimSpace(summary) == "" {
		log.WithInt64("chatID", chatID).
			Warn("LLM returned empty summary during summarization with instructions")
		return "", fmt.Errorf("LLM returned empty summary")
	}

	log.WithInt64("chatID", chatID).
		WithInt("summaryLength", len(summary)).
		Debug("Generated AI summary with instructions")

	return summary, nil
}

// RandStringBytesMaskImprSrc returns a random hexadecimal string of length n.
func RandStringBytesMaskImprSrc(n int) string {
	b := make([]byte, (n+1)/2) // can be simplified to n/2 if n is always even

	if _, err := randSrc.Read(b); err != nil {
		panic(err)
	}
	return hex.EncodeToString(b)[:n]
}

// PrepareSystemPromptMsg creates a system prompt message based on the provided
// system prompt, context, memory, available skills, and available agents.
func PrepareSystemPromptMsg(systemPrompt, context, memory, availableSkills, availableAgents, skillsPath string) (*models.Message, error) {
	if systemPrompt == "" {
		return nil, fmt.Errorf("system prompt is empty")
	}

	tpl := `
{{ .SystemPrompt }}

{{- if .Context }}
<context_summary>
{{ .Context }}
</context_summary>
{{ end }}

{{- if .PinnedMemory }}
<pinned_memory>
{{ .PinnedMemory }}
</pinned_memory>
{{ end }}

{{- if .AvailableAgents }}
<available_agents>
{{ .AvailableAgents }}
</available_agents>
{{ end }}
`
	values := map[string]any{
		"SystemPrompt":    systemPrompt,
		"Context":         context,
		"PinnedMemory":    memory,
		"AvailableAgents": availableAgents,
	}
	promptMsg, err := prompts.RenderTemplate(tpl, prompts.TemplateFormatGoTemplate, values)
	if err != nil {
		log.Error("Failed to render system prompt template")
		return nil, err
	}
	tpl = promptMsg

	return &models.Message{
		ID:   0,
		Role: "system",
		Text: tpl,
	}, nil
}
