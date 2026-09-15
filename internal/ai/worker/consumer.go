package worker

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/cenkalti/backoff/v5"
	"github.com/hornwind/tg-harness/internal/ai/msghandler"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/commands"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/pkg/logging"
)

var log = logging.GetLogger()

// -------------------- Queue Error Types --------------------

// Define queue error types for better error handling
var (
	ErrQueueEmpty   = errors.New("queue is empty")
	ErrQueueTimeout = errors.New("queue operation timed out")
	ErrQueueFull    = errors.New("queue is full")

	backoffMaxInterval = 5 * time.Minute
	answerCooldown     = 30 * time.Second

	// maxWordAccumulation            int64         = 768
	// minWordAccumulation            int64         = 192
	// accumulationDebounce           time.Duration = 4 * time.Minute
	// accumulationThresholdDecrement int64         = 32

	maxWordAccumulation            int64         = 896
	minWordAccumulation            int64         = 192
	accumulationDebounce           time.Duration = 4 * time.Minute
	accumulationThresholdDecrement int64         = 24
	accumulationFlushInterval      time.Duration = 3 * time.Hour

	// silentOutputToken is the wire-protocol sentinel the LLM emits to request
	// "no visible output" for system-initiated turns (cron and summarization).
	// The agent instruction prompt (out of scope for this package) must emit
	// exactly this token when it has nothing to report; drift between the prompt
	// and this value breaks suppression. See features/silent-output/spec/spec.md.
	silentOutputToken = "SILENT_OUTPUT"
)

// -------------------- Consumer Architecture --------------------

// ConsumerConfig holds configuration for the consumer
type ConsumerConfig struct {
	Repository       models.Repository `validate:"required"`
	ResponseInterval time.Duration     `validate:"required,min=1s"`
}

// Global consumer configuration
var consumerConfig *ConsumerConfig

// SetConsumerConfig sets the global consumer configuration
func SetConsumerConfig(config *ConsumerConfig) {
	consumerConfig = config
}

// GetConsumerConfig returns the global consumer configuration
func GetConsumerConfig() *ConsumerConfig {
	return consumerConfig
}

// intervalState tracks the state for interval-based responses per chat
type intervalState struct {
	lastResponseTime time.Time
	ticker           *time.Ticker
}

// intervalStates is a thread-safe map for tracking interval states per chat
var intervalStates = struct {
	sync.RWMutex
	states map[int64]*intervalState
}{
	states: make(map[int64]*intervalState),
}

type MessageRuler struct {
	chatID          int64
	accumulationLim *int64
	lastAnswer      *time.Time
	triggerCh       chan struct{}
	backoff         *backoff.ExponentialBackOff
	queue           *queuepool.ChatQueue
}

func NewMessageRuler(chatID int64, triggerCh chan struct{}) *MessageRuler {
	accumulationLim := new(int64)
	*accumulationLim = maxWordAccumulation

	lastAnswer := new(time.Time)
	*lastAnswer = time.Now()

	bcf := backoff.NewExponentialBackOff()
	bcf.InitialInterval = answerCooldown
	bcf.MaxInterval = backoffMaxInterval

	q := queuepool.GetQueuePool().GetChatQueue(chatID)
	return &MessageRuler{
		chatID:          chatID,
		accumulationLim: accumulationLim,
		lastAnswer:      lastAnswer,
		triggerCh:       triggerCh,
		backoff:         bcf,
		queue:           q,
	}
}

// RunConsumer is the main consumer loop that processes messages for a specific chat
// It orchestrates the complete data flow: queue consumption -> storage -> AI processing -> response
func RunConsumer(ctx context.Context, chatID int64) error {
	log.Debugf("[RunConsumer] starting consumer for chat %d", chatID)

	// Initialize interval tracking for this chat
	initializeIntervalState(chatID)
	defer cleanupIntervalState(chatID)

	// Get the chat-specific queue
	// q := queuepool.GetQueuePool().GetChatQueue(chatID)
	// if q == nil {
	// 	log.Debugf("[RunConsumer] queue not found for chat %d -> exiting", chatID)
	// 	return nil // Normal exit - queue disappeared
	// }

	// Create a ticker for queue polling to replace busy-waiting
	pollTicker := time.NewTicker(500 * time.Millisecond)
	defer pollTicker.Stop()

	triggerCh := make(chan struct{}, 1)
	defer close(triggerCh)

	mr := NewMessageRuler(chatID, triggerCh)

	// bcf := backoff.NewExponentialBackOff()
	// bcf.InitialInterval = answerCooldown
	// bcf.MaxInterval = backoffMaxInterval

	backoffTicker := backoff.NewTicker(mr.backoff)
	defer backoffTicker.Stop()

	// accumulationLim := new(int64)
	// *accumulationLim = maxWordAccumulation

	// lastAnswer := new(time.Time)
	// *lastAnswer = time.Now()

	// Main consumer loop with improved efficiency
	for {
		select {
		case <-ctx.Done():
			log.Debugf("[RunConsumer] context canceled for chat %d -> exiting", chatID)
			return nil

		case <-pollTicker.C:
			// Check if the queue has messages
			if !mr.queue.Inputs.IsEmpty() {
				if err := mr.msgRuler(ctx); err != nil {
					log.Errorf("[RunConsumer] error processing queue messages for chat %d: %v", chatID, err)
					// Continue processing despite errors
				}
			}
		case <-mr.triggerCh: // Trigger channel for immediate processing (mentions, replies)
			// This enables priority message processing for interactive message types
			// Reply and mention messages need immediate attention regardless of polling cycle
			if !mr.queue.Inputs.IsEmpty() {
				if err := mr.msgRuler(ctx); err != nil {
					log.Errorf("[RunConsumer] error processing queue messages for chat %d: %v", chatID, err)
					// Continue processing despite errors to maintain system availability
				}
			}
		case <-backoffTicker.C:
			log.Debugf("[RunConsumer] checkAccumulation triggered for chat %d", chatID)
			if mr.queue.Inputs.IsEmpty() {
				if err := mr.checkAccumulation(ctx); err != nil {
					log.Errorf("[RunConsumer] error handle accumulation for chat %d: %v", chatID, err)
				}
			}
		}
	}
}

func (mr *MessageRuler) msgRuler(ctx context.Context) error {
	carriage, err := consumeMessageWithContext(ctx, mr.queue)
	// carriage, err := mr.queue.Inputs.Get()
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return nil // Context canceled, exit gracefully
		}
		return err
	}

	// Count every dequeued message before any routing/branching so all message
	// types are recorded exactly once per dequeue. Cardinality of msg_type is
	// bounded by the fixed models.MsgType constant set.
	chatIDStr := strconv.FormatInt(mr.chatID, 10)
	metrics.MessagesTotal.WithLabelValues(chatIDStr, string(carriage.MsgType)).Inc()

	// Generate unique request ID and store in context for this request lifecycle
	requestID := requeststate.GenerateRequestID(mr.chatID)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	log.WithString("requestID", requestID).
		WithInt64("chatID", mr.chatID).
		Debug("Processing message with request lifecycle")

	handler := msghandler.GetMessageHandler()

	switch carriage.MsgType {
	case models.MsgTypePrivate:
		answerCarriage, err := handler.HandleImmediateResponse(ctx, mr.chatID, carriage)
		if err != nil {
			return err
		}
		return mr.queue.Outputs.Offer(answerCarriage)

	case models.MsgTypeInternalThinking:
		if err := handler.HandleInternalThinking(ctx, mr.chatID, carriage); err != nil {
			log.WithString("chatID", fmt.Sprintf("%d", mr.chatID)).
				WithError(err).
				Warn("HandleInternalThinking failed")
		}
		// Handle reply message with context injection and summarization
		// answerCarriage, err := handler.HandleReplyResponse(ctx, mr.chatID, carriage)
		// if err != nil {
		// 	log.WithString("chatID", fmt.Sprintf("%d", mr.chatID)).
		// 		WithError(err).
		// 		Warn("HandleReplyResponse failed")
		// }
		// // Thread-safe atomic reset of accumulation limit
		// atomic.StoreInt64(mr.accumulationLim, maxWordAccumulation)
		// *mr.lastAnswer = time.Now()
		// return mr.queue.Outputs.Offer(answerCarriage)

	case models.MsgTypeMention, models.MsgTypeReply:
		// Handle mention message the same as reply with context injection and summarization
		answerCarriage, err := handler.HandleReplyResponse(ctx, mr.chatID, carriage)
		if err != nil {
			log.WithString("chatID", fmt.Sprintf("%d", mr.chatID)).
				WithString("MsgType", string(carriage.MsgType)).
				WithError(err).
				Warn("HandleReplyResponse failed")
		}
		// Thread-safe atomic reset of accumulation limit
		atomic.StoreInt64(mr.accumulationLim, maxWordAccumulation)
		*mr.lastAnswer = time.Now()
		return mr.queue.Outputs.Offer(answerCarriage)

	case models.MsgTypeCron:
		answerCarriage, err := handler.HandleReplyResponse(ctx, mr.chatID, carriage)
		if err != nil {
			log.WithString("chatID", fmt.Sprintf("%d", mr.chatID)).
				WithString("MsgType", string(carriage.MsgType)).
				WithError(err).
				Warn("Handle cron ReplyResponse failed")
		}
		return mr.offerCronAnswer(carriage, answerCarriage)

	case models.MsgTypeCommand:
		return mr.executeCommand(ctx, carriage)
	}

	// Accumulate message
	log.WithString("chatID", fmt.Sprintf("%d", mr.chatID)).Debug("Accumulate message")
	// handle other message types
	if err := accumulationMessage(mr.chatID, carriage); err != nil {
		return err
	}

	// Trigger the message processing pipeline
	mr.triggerCh <- struct{}{}

	return nil
}

// consumeMessageWithTimeout attempts to consume a message from the queue with context timeout.
//
// This function provides timeout-safe message consumption that respects context cancellation.
// It wraps the blocking queue operation in a goroutine to prevent the main consumer loop
// from hanging on queue operations that might block indefinitely.
//
// Parameters:
//   - ctx: Context for timeout and cancellation handling
//   - q: Chat queue containing messages to be consumed
//
// Returns:
//   - *models.Carriage: Consumed message carriage
//   - error: Error if queue operation fails or context is cancelled
//
// Implementation Notes:
// - Uses goroutine pattern to make blocking queue operations context-aware
// - Buffered channels prevent goroutine leaks if context is cancelled
// - This approach is safer than direct blocking queue operations in concurrent systems
func consumeMessageWithContext(ctx context.Context, q *queuepool.ChatQueue) (*models.Carriage, error) {
	// Create buffered channels for the queue operation result
	// Buffered channels prevent goroutine leaks if context is cancelled during operation
	resultChan := make(chan *models.Carriage, 1)
	errChan := make(chan error, 1)

	// Start a goroutine to perform the potentially blocking queue operation
	// This isolates the blocking operation from the main select loop
	// and allows proper context cancellation handling
	go func() {
		carriage, err := q.Inputs.Get()
		if err != nil {
			log.Debug("[RunConsumer] consumeMessageWithContext error: ", err)
			errChan <- err
			return
		}
		resultChan <- carriage
	}()

	// Wait for either the result, error, or context cancellation
	// This pattern ensures the function respects context timeout and cancellation
	select {
	case carriage := <-resultChan:
		return carriage, nil
	case err := <-errChan:
		return nil, err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

// consumeMessage attempts to consume a message from the queue
func consumeMessage(q *queuepool.ChatQueue) (*models.Carriage, error) {
	carriage, err := q.Inputs.Get()
	if err != nil {
		return nil, fmt.Errorf("queue get error: %w", err)
	}
	return carriage, nil
}

// storeMessage stores a message in the context bucket with appropriate prefix
func accumulationMessage(chatID int64, carriage *models.Carriage) error {
	log.Debugf("[RunConsumer] storing message for chat %d", chatID)

	// Convert chatID to string for the context bucket name
	bucketName := fmt.Sprintf("%d", chatID)

	// Get the repository instance from global config
	config := GetConsumerConfig()
	if config == nil || config.Repository == nil {
		log.Warnf("[RunConsumer] repository not configured, message storage skipped for chat %d", chatID)
		return nil
	}

	// Get the context bucket for this chat
	ctxBucket, err := config.Repository.GetCtxBucket(bucketName)
	if err != nil {
		return fmt.Errorf("failed to get context bucket for chat %d: %w", chatID, err)
	}

	// Store the message
	messages := []models.Message{*carriage.Msg}
	if err := ctxBucket.StoreMessages("accumulation", messages); err != nil {
		return fmt.Errorf("failed to store messages for chat %d: %w", chatID, err)
	}

	log.Debugf("[RunConsumer] successfully stored message for chat %d", chatID)
	return nil
}

// shouldGenerateIntervalResponse checks if an interval response should be generated
func shouldGenerateIntervalResponse(chatID int64) bool {
	config := GetConsumerConfig()
	if config == nil || config.ResponseInterval <= 0 {
		return false // Interval responses disabled
	}

	intervalStates.RLock()
	state, exists := intervalStates.states[chatID]
	intervalStates.RUnlock()

	if !exists {
		return false // No state for this chat
	}

	elapsed := time.Since(state.lastResponseTime)
	return elapsed >= config.ResponseInterval
}

// initializeIntervalState sets up interval tracking for a chat
func initializeIntervalState(chatID int64) {
	config := GetConsumerConfig()
	if config == nil || config.ResponseInterval <= 0 {
		return // Interval responses disabled
	}

	intervalStates.Lock()
	defer intervalStates.Unlock()

	if _, exists := intervalStates.states[chatID]; !exists {
		intervalStates.states[chatID] = &intervalState{
			lastResponseTime: time.Now(),
			ticker:           time.NewTicker(config.ResponseInterval),
		}
	}
}

// cleanupIntervalState removes interval tracking for a chat
func cleanupIntervalState(chatID int64) {
	intervalStates.Lock()
	defer intervalStates.Unlock()

	if state, exists := intervalStates.states[chatID]; exists {
		if state.ticker != nil {
			state.ticker.Stop()
		}
		delete(intervalStates.states, chatID)
	}
}

// updateLastResponseTime updates the last response time for a chat
func updateLastResponseTime(chatID int64) {
	intervalStates.Lock()
	defer intervalStates.Unlock()

	if state, exists := intervalStates.states[chatID]; exists {
		state.lastResponseTime = time.Now()
	}
}

// isSilentAnswer reports whether c is a "stay silent" answer: the trimmed
// answer text equals silentOutputToken (case-insensitive, full-token equality).
// It is nil-safe over both the *Carriage and its *Message and never panics;
// this covers the TOCTOU in checkAccumulation where HandleAccumulationResponse
// can return (nil, nil) after its independent re-read of the accumulation bucket.
func isSilentAnswer(c *models.Carriage) bool {
	if c == nil || c.Msg == nil {
		return false
	}
	return strings.EqualFold(strings.TrimSpace(c.Msg.Text), silentOutputToken)
}

// offerCronAnswer completes a MsgTypeCron turn: run the per-turn resets, then
// either suppress (log + skip Offer) when the answer is the sentinel, or Offer
// the answer as before. Suppression is part of the silent-output feature; see
// features/silent-output/spec/spec.md (FR-2, FR-6).
func (mr *MessageRuler) offerCronAnswer(inCarriage, answerCarriage *models.Carriage) error {
	// Thread-safe atomic reset of accumulation limit
	atomic.StoreInt64(mr.accumulationLim, maxWordAccumulation)
	*mr.lastAnswer = time.Now()
	if isSilentAnswer(answerCarriage) {
		log.WithInt64("chatID", mr.chatID).
			WithString("msgType", string(inCarriage.MsgType)).
			Info("output suppressed: sentinel answer")
		return nil
	}
	return mr.queue.Outputs.Offer(answerCarriage)
}

// executeCommand dispatches a command carriage to its registered function,
// runs it synchronously in the chat's consumer goroutine (serialized with
// the chat's other traffic by the per-chat queue), and relays the outcome
// to the user through a reply carriage. The command carriage itself is
// never stored, and this path deliberately leaves all accumulation state
// (lastAnswer, accumulationLim, triggerCh) untouched.
func (mr *MessageRuler) executeCommand(ctx context.Context, carriage *models.Carriage) error {
	start := time.Now()

	name, username, payload := "", "", ""
	if carriage.Msg != nil {
		name = carriage.Msg.Text
		username = carriage.Msg.Username
		payload = carriage.Msg.Instructions
	}

	cmd, ok := commands.Lookup(name)
	if !ok {
		// Cannot happen via telebot registration; defends against future
		// manual enqueue drift. Warn and drop without a reply.
		log.WithString("command", name).
			WithInt64("chatID", mr.chatID).
			Warn("unknown command dropped")
		return nil
	}

	replyText, execErr := cmd.Execute(ctx, commands.Request{
		ChatID:   mr.chatID,
		Username: username,
		Payload:  payload,
	})
	outcome := "success"
	if execErr != nil {
		// The user has been answered with the error text; propagating the
		// error would re-enter consumer backoff after the fact.
		outcome = "error"
		replyText = execErr.Error()
	}

	reply := &models.Carriage{
		ChatID:    mr.chatID,
		MsgType:   models.MsgTypeIntervalResponse,
		Recipient: carriage.Recipient,
		// Non-nil Msg is mandatory: the router's response path silently
		// drops carriages without one. Role "assistant" matches the
		// existing interval-output convention.
		Msg: models.NewMessage(true, 0, "", "assistant", replyText, "", ""),
	}

	offerErr := mr.queue.Outputs.Offer(reply)

	log.WithString("command", name).
		WithInt64("chatID", mr.chatID).
		WithString("username", username).
		WithString("outcome", outcome).
		WithInt64("durationMs", time.Since(start).Milliseconds()).
		Info("command executed")

	return offerErr
}

// sendSummaryAnswer sends a summarization turn's answer to the output queue,
// unless the answer is the silent sentinel (in which case it logs the
// suppression and returns nil without sending). A non-sentinel send error is
// returned to the caller; the per-turn resets in checkAccumulation run only
// when this returns nil. See features/silent-output/spec/spec.md (FR-3, FR-5, FR-6).
func (mr *MessageRuler) sendSummaryAnswer(sumAnswer *models.Carriage) error {
	// FR-5: a nil carriage is neither a silent answer nor a real answer. This
	// guard executes before the offer/send call and before isSilentAnswer, so it
	// also covers the TOCTOU window in checkAccumulation where
	// HandleAccumulationResponse can return (nil, nil) after the accumulation
	// bucket is emptied between the consumer's pre-check and the handler's
	// independent re-read. Returning nil here (no suppression log, no send)
	// prevents sendResponseToQueue from dereferencing the nil carriage and
	// panicking on its success log.
	if sumAnswer == nil {
		return nil
	}
	if isSilentAnswer(sumAnswer) {
		log.WithInt64("chatID", mr.chatID).
			WithString("msgType", string(sumAnswer.MsgType)).
			Info("output suppressed: sentinel answer")
		return nil
	}
	if err := mr.sendResponseToQueue(sumAnswer); err != nil {
		log.WithError(err).
			WithInt64("chatID", mr.chatID).
			Error("failed to send response to queue")
		return fmt.Errorf("failed to send response to queue for chat %d: %w", mr.chatID, err)
	}
	return nil
}

// sendResponseToQueue sends a response carriage to the Outputs queue
func (mr *MessageRuler) sendResponseToQueue(carriage *models.Carriage) error {
	// Use the blocking queue's Offer method to send the response
	err := mr.queue.Outputs.Offer(carriage)
	if err != nil {
		if errors.Is(err, ErrQueueFull) {
			return ErrQueueFull
		}
		return fmt.Errorf("failed to send response to queue: %w", err)
	}

	log.Debugf("[RunConsumer] successfully sent response to queue for chat %d", carriage.ChatID)
	return nil
}

// Check messages for accumulation and trigger answer if requirements are met
func (mr *MessageRuler) checkAccumulation(ctx context.Context) error {
	bucketName := strconv.FormatInt(mr.chatID, 10)
	var wordcount atomic.Int64

	// Get the repository instance from global config
	config := GetConsumerConfig()
	if config == nil || config.Repository == nil {
		log.Warnf("[RunConsumer] repository not configured, message storage skipped for chat %d", mr.chatID)
		return nil
	}

	// Get the context bucket for this chat
	ctxBucket, err := config.Repository.GetCtxBucket(bucketName)
	if err != nil {
		return fmt.Errorf("failed to get context bucket for chat %d: %w", mr.chatID, err)
	}
	accumulated, err := ctxBucket.GetCurrentContext("accumulation")
	if err != nil {
		log.WithError(err).
			WithInt64("chatID", mr.chatID).
			Error("failed to get accumulation context")
		return fmt.Errorf("failed to get accumulation context for chat %d: %w", mr.chatID, err)
	}

	if len(accumulated) == 0 {
		return nil
	}

	for _, v := range accumulated {
		w := messageWords(v.StringWithoutInstructions())
		wordcount.Add(int64(w))
	}

	handler := msghandler.GetMessageHandler()

	curWordcount := wordcount.Load()
	log.Debugf("accumulation context word count: %d", curWordcount)
	currentLimit := atomic.LoadInt64(mr.accumulationLim)
	if curWordcount < currentLimit {
		if time.Since(*mr.lastAnswer) > accumulationDebounce {
			// Thread-safe atomic decrement with minimum bound
			newLimit := max(currentLimit-accumulationThresholdDecrement, minWordAccumulation)
			atomic.StoreInt64(mr.accumulationLim, newLimit)
		}

		if time.Since(*mr.lastAnswer) > accumulationFlushInterval {
			log.Debugf("Cleanup accumulation bucket after %s, current wordcount: %d", accumulationFlushInterval, curWordcount)
			handler.CleanupAccumulation(ctx, mr.chatID)
			return nil
		}

		log.Debugf("accumulation context too short (%d), no action needed, current threshold: %d", curWordcount, atomic.LoadInt64(mr.accumulationLim))
		return nil
	}

	log.Debugf("accumulation context reached threshold (%d), triggering answer", curWordcount)

	// Generate unique request ID and store in context for this request lifecycle
	// This is required by tools (e.g., sequentialthinking) that depend on request-scoped state
	requestID := requeststate.GenerateRequestID(mr.chatID)
	ctx = requeststate.SetRequestIDInContext(ctx, requestID)

	sumAnswer, err := handler.HandleAccumulationResponse(ctx, mr.chatID)
	if err != nil {
		log.WithError(err).
			WithInt64("chatID", mr.chatID).
			Error("failed to handle accumulation response")
		return fmt.Errorf("failed to handle accumulation response for chat %d: %w", mr.chatID, err)
	}
	// Suppression convention: if the summary answer is exactly silentOutputToken,
	// skip the output-queue send and complete the turn normally (resets still run).
	// On a non-sentinel answer, send as today; a send error returns early and the
	// resets below do NOT run (existing error path, unchanged).
	// See features/silent-output/spec/spec.md.
	if err := mr.sendSummaryAnswer(sumAnswer); err != nil {
		return err
	}

	mr.backoff.Reset()
	// Thread-safe atomic reset of accumulation limit
	atomic.StoreInt64(mr.accumulationLim, maxWordAccumulation)
	*mr.lastAnswer = time.Now()
	return nil
}

// returns the length of the message in words
func messageWords(msg string) int {
	return len(strings.Fields(msg))
}
