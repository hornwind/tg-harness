package worker

import (
	"context"
	"errors"
	"fmt"
	"github.com/hornwind/tg-harness/pkg/config"
	"strconv"
	"strings"
	"sync/atomic"
	"time"

	"github.com/adrianbrad/queue"
	"github.com/cenkalti/backoff/v5"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendmessage"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendsticker"
	"github.com/hornwind/tg-harness/internal/commands"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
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

// chatHandler is the entire message-handler surface the worker dispatches
// through. It exists so worker tests inject fakes instead of a real LLM
// backend, and so the worker has exactly one expensive-dispatch boundary.
// The concrete message handler satisfies it structurally.
type chatHandler interface {
	HandleImmediateResponse(ctx context.Context, chatID int64, carriage *models.Carriage) (*models.Carriage, error)
	HandleInternalThinking(ctx context.Context, chatID int64, carriage *models.Carriage) error
	HandleReplyResponse(ctx context.Context, chatID int64, carriage *models.Carriage) (*models.Carriage, error)
	CleanupAccumulation(ctx context.Context, chatID int64) error
	HandleAccumulationResponse(ctx context.Context, chatID int64) (*models.Carriage, error)
}

// ConsumerConfig holds configuration for the consumer
type ConsumerConfig struct {
	Repository      models.Repository `validate:"required"`
	Handler         chatHandler
	PrepareStickers func(context.Context, *models.Carriage) error
	// RecoverAccumulationAck is a storage lifecycle hook (recover a leftover
	// accumulation acknowledgment intent), not a handler method: it needs the
	// repository, which the handler seam deliberately does not expose.
	RecoverAccumulationAck func(context.Context, int64) error
}

// resolveHandler returns the configured handler or an actionable error.
func resolveHandler() (chatHandler, error) {
	cfg := GetConsumerConfig()
	if cfg == nil || cfg.Handler == nil {
		return nil, fmt.Errorf("message handler is not configured: set the handler on the consumer configuration before the worker processes messages")
	}
	return cfg.Handler, nil
}

// genericFailureReplyText is the user-visible text for failed user-addressed
// turns when no cause error is available (the defensive nil-carriage path).
// When a cause exists, the reply embeds its root cause via
// failureReplyWithCauseFormat.
const genericFailureReplyText = "Sorry - I could not process that message. Please try again later."

// failureReplyWithCauseFormat renders the failure reply when the handler
// returned an error: the root cause explains the rejection (e.g. a
// content-policy 400) better than a generic retry hint.
const failureReplyWithCauseFormat = "Sorry - I could not process that message: %s"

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

type MessageRuler struct {
	chatID          int64
	accumulationLim *int64
	lastAnswer      *time.Time
	triggerCh       chan struct{}
	backoff         *backoff.ExponentialBackOff
	queue           *queuepool.ChatQueue
	// offer is the actor-injected output callback; when set, every output
	// offer routes through it (retaining retry on full queue). A bare ruler
	// without an actor delivers single-attempt.
	offer func(ctx context.Context, carriage *models.Carriage) error

	// turnDispatched marks that a message type actually dispatched through
	// the handler seam on the current call; only such turns count as
	// expensive successes for lifecycle probation.
	turnDispatched bool
}

func NewMessageRuler(chatID int64, triggerCh chan struct{}) (*MessageRuler, error) {
	accumulationLim := new(int64)
	*accumulationLim = maxWordAccumulation

	lastAnswer := new(time.Time)
	*lastAnswer = time.Now()

	bcf := backoff.NewExponentialBackOff()
	bcf.InitialInterval = answerCooldown
	bcf.MaxInterval = backoffMaxInterval

	q, ok := queuepool.GetQueuePool().LookupChatQueue(chatID)
	if !ok {
		// The queue vanished between discovery and consumer start. Creating
		// it here would resurrect a removed queue; refusing to start is the
		// safe outcome.
		return nil, fmt.Errorf("chat queue for chat %d is not present: refusing to recreate a removed queue", chatID)
	}
	log.WithInt64("chatID", chatID).Debug("consumer started for chat")
	return &MessageRuler{
		chatID:          chatID,
		accumulationLim: accumulationLim,
		lastAnswer:      lastAnswer,
		triggerCh:       triggerCh,
		backoff:         bcf,
		queue:           q,
	}, nil
}

// RunConsumer runs the chat actor main loop: queue consumption -> storage ->
// AI processing -> response, with startup recovery and idle retirement. The
// supervisor's spawn wrapper owns the lifecycle exit report; this entry
// point exists for direct callers and returns the actor's classified error.
func RunConsumer(ctx context.Context, chatID int64) error {
	// No pool here: pool-backed dispatch runs through the supervisor's
	// spawn path, which owns the expensive-work pool.
	// Direct callers get the default retirement window; the supervisor's
	// spawn path always carries the configured timeout.
	rep := runChatActor(ctx, chatID, 0, 10*time.Minute, nil, nil)
	if rep.reason == exitClean {
		return nil
	}
	return rep.err
}

func (mr *MessageRuler) msgRuler(ctx context.Context) (turnErr error) {
	carriage, err := consumeMessageWithContext(ctx, mr.queue)
	// carriage, err := mr.queue.Inputs.Get()
	if err != nil {
		if errors.Is(err, context.Canceled) {
			return nil // Context canceled, exit gracefully
		}
		return err
	}

	if ctx.Err() != nil {
		// The item is already removed from the queue, so it has an owner:
		// this consumer. Shutdown cancels in flight by contract, so the item
		// is dropped deliberately - logged, never silently abandoned. The
		// drop returns before the metrics block: a dropped item is
		// log-observed but not counted as consumed.
		log.WithInt64("chatID", mr.chatID).
			WithString("msgType", string(carriage.MsgType)).
			Warn("context canceled after dequeue, dropping owned message")
		return nil //nolint:nilerr // Cancellation after dequeue is a clean shutdown with an explicitly logged drop.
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

	if cfg := GetConsumerConfig(); cfg != nil && cfg.PrepareStickers != nil {
		if err := cfg.PrepareStickers(ctx, carriage); err != nil {
			return err
		}
	}

	switch carriage.MsgType {
	case models.MsgTypePrivate, models.MsgTypeMention, models.MsgTypeReply:
		var finish func(error) error
		ctx = sendmessage.Bind(ctx, mr.sendMessage)
		ctx = sendsticker.Bind(ctx, mr.sendSticker)
		if cfg := config.GetConfig(); cfg == nil || cfg.SteeringModeEnabled {
			ctx, finish = mr.steeringContext(ctx)
		} else {
			finish = func(err error) error { return err }
		}
		defer func() { turnErr = finish(turnErr) }()
	}

	// Handler resolution is per dispatching branch: command turns and the
	// accumulation path run no handler work, so they stay dispatchable with
	// no handler configured.
	switch carriage.MsgType {
	case models.MsgTypePrivate:
		handler, err := resolveHandler()
		if err != nil {
			return err
		}
		mr.turnDispatched = true
		answerCarriage, err := handler.HandleImmediateResponse(ctx, mr.chatID, carriage)
		if err != nil {
			return err
		}
		return mr.deliver(ctx, answerCarriage)

	case models.MsgTypeInternalThinking:
		handler, err := resolveHandler()
		if err != nil {
			return err
		}
		mr.turnDispatched = true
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
		handler, err := resolveHandler()
		if err != nil {
			return err
		}
		mr.turnDispatched = true
		answerCarriage, err := handler.HandleReplyResponse(ctx, mr.chatID, carriage)
		if err != nil {
			// A failed turn must not look completed: no reset, no nil offer.
			// The user addressed the bot directly, so they get one failure
			// reply carrying the root cause; the full chain stays in this
			// log line.
			log.WithInt64("chatID", mr.chatID).
				WithString("msgType", string(carriage.MsgType)).
				WithError(err).
				Warn("reply handling failed")
			if offerErr := mr.offerFailureReply(ctx, carriage, err); offerErr != nil {
				// The turn error stays primary; the delivery failure rides
				// along so both remain observable.
				return errors.Join(err, offerErr)
			}
			return err
		}
		if answerCarriage == nil {
			// Defensive: a (nil, nil) return is a handler contract violation;
			// treat it as a failed turn rather than offering nil.
			log.WithInt64("chatID", mr.chatID).Warn("reply handler returned no carriage")
			if offerErr := mr.offerFailureReply(ctx, carriage, nil); offerErr != nil {
				return errors.Join(fmt.Errorf("reply handler returned no carriage for chat %d", mr.chatID), offerErr)
			}
			return fmt.Errorf("reply handler returned no carriage for chat %d", mr.chatID)
		}
		// Thread-safe atomic reset of accumulation limit
		atomic.StoreInt64(mr.accumulationLim, maxWordAccumulation)
		*mr.lastAnswer = time.Now()
		return mr.deliver(ctx, answerCarriage)

	case models.MsgTypeCron:
		handler, err := resolveHandler()
		if err != nil {
			return err
		}
		mr.turnDispatched = true
		answerCarriage, err := handler.HandleReplyResponse(ctx, mr.chatID, carriage)
		if err != nil || answerCarriage == nil {
			// Cron turns have no waiting user: log only, no failure reply,
			// no resets, no offer.
			log.WithInt64("chatID", mr.chatID).
				WithString("msgType", string(models.MsgTypeCron)).
				WithError(err).
				Warn("cron handling failed")
			if err == nil {
				err = fmt.Errorf("cron handler returned no carriage for chat %d", mr.chatID)
			}
			return err
		}
		return mr.offerCronAnswer(ctx, carriage, answerCarriage)

	case models.MsgTypeCommand:
		return mr.executeCommand(ctx, carriage)

	case models.MsgTypeToolNotice:
		// History-only: store the notice and stop. No handler, no turn, no
		// accumulation write, and no output carriage.
		storeToolNotice(mr.chatID, carriage)
		return nil
	}

	// Accumulate message
	log.WithString("chatID", fmt.Sprintf("%d", mr.chatID)).Debug("Accumulate message")
	// handle other message types
	if err := accumulationMessage(mr.chatID, carriage); err != nil {
		return err
	}

	// Wake the consumer loop without ever blocking it: this goroutine is the
	// channel's only receiver, so a blocking send on a full channel deadlocks
	// the chat against itself. A dropped trigger is safe because the 500ms poll
	// ticker re-checks the queue within one tick.
	select {
	case mr.triggerCh <- struct{}{}:
	default:
	}

	return nil
}

// consumeMessageWithContext removes the head item from the chat input queue.
// The queue's Get is nonblocking when empty, so a synchronous call needs no
// goroutine to stay cancellation-safe. Cancellation is checked first so an
// already-canceled context never removes an item; once Get returns, the
// caller owns that item from that instant. The precheck is not an atomic
// cancel/dequeue guarantee - Get is synchronous and nonblocking, so there is
// no interleaving gap between the check and the dequeue.
func consumeMessageWithContext(ctx context.Context, q *queuepool.ChatQueue) (*models.Carriage, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	carriage, err := q.Inputs.Get()
	if err != nil {
		return nil, err
	}
	log.WithInt64("chatID", carriage.ChatID).
		WithString("msgType", string(carriage.MsgType)).
		Debug("message received from queue")
	return carriage, nil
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

	// Store the message. Records written without a timestamp get one at
	// ingestion, once: the expiry clock reads stored timestamps, so a blank
	// timestamp would make the record look legacy-old on every future
	// check. Fill, never overwrite - an existing timestamp is
	// authoritative. The dereferenced copy is what lands in storage; the
	// caller's carriage message is never mutated.
	messages := []models.Message{*carriage.Msg}
	if messages[0].Timestamp == "" {
		messages[0].Timestamp = time.Now().Format(time.RFC1123Z)
	}
	if err := ctxBucket.StoreMessages("accumulation", messages); err != nil {
		return fmt.Errorf("failed to store messages for chat %d: %w", chatID, err)
	}

	log.Debugf("[RunConsumer] successfully stored message for chat %d", chatID)
	return nil
}

// storeToolNotice persists an assistant-role background-failure notice in the
// chat's main history bucket (the empty prefix) and does nothing else: a tool
// notice is bot-only history for later context builds, so this path never
// resolves a handler, creates a turn, touches accumulation state, or offers
// output. Storage is best-effort: the queue item is already consumed and the
// producer logged the generation outcome, so a failure is logged and swallowed
// instead of retried or escalated.
func storeToolNotice(chatID int64, carriage *models.Carriage) {
	logger := log.WithInt64("chatID", chatID).
		WithString("msgType", string(carriage.MsgType))

	if carriage.Msg == nil || strings.TrimSpace(carriage.Msg.Text) == "" {
		logger.Warn("ignoring empty tool notice")
		return
	}

	cfg := GetConsumerConfig()
	if cfg == nil || cfg.Repository == nil {
		logger.Warn("repository not configured, tool notice not stored")
		return
	}

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBucket, err := cfg.Repository.GetCtxBucket(bucketName)
	if err != nil {
		logger.WithError(err).Warn("failed to resolve history bucket for tool notice")
		return
	}

	// Copy before filling the timestamp: the caller's carriage message is
	// shared and must never be mutated by the storage path.
	msg := *carriage.Msg
	// A local assistant notice has no request-time user instruction.
	msg.Instructions = ""
	if msg.Timestamp == "" {
		msg.Timestamp = time.Now().Format(time.RFC1123Z)
	}
	if err := ctxBucket.StoreMessages("", []models.Message{msg}); err != nil {
		logger.WithError(err).Warn("failed to store tool notice")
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

// Output-retry backpressure: when the chat's output queue is full the
// completed carriage is retained and only the enqueue is retried. The
// interval doubles up to the cap; cancellation drops the output with a log
// line (a deliverable answer is never dropped outside shutdown). Both are
// variables so tests can shorten them.
var (
	outputRetryInitialInterval = 200 * time.Millisecond
	outputRetryMaxInterval     = 5 * time.Second
)

// logOutputStall and logOutputDrop are func vars because the logging
// package has no observer: tests swap them to observe episodes and fields.
// They never receive output content - only the chat identity, the pending
// interval, and the error.
var (
	logOutputStall = func(chatID int64, interval time.Duration) {
		log.WithInt64("chatID", chatID).
			WithInt64("retryIntervalMs", interval.Milliseconds()).
			Warn("output queue full, retaining carriage and retrying enqueue")
	}
	logOutputDrop = func(chatID int64, err error) {
		log.WithInt64("chatID", chatID).
			WithError(err).
			Warn("context canceled while output retained, dropping carriage")
	}
)

// offerOnce is the sole raw output-queue offer primitive: it rejects nil,
// maps the queue dependency's full sentinel to this package's full-queue
// error at the boundary, and never retries.
func offerOnce(q *queuepool.ChatQueue, carriage *models.Carriage) error {
	if carriage == nil {
		return fmt.Errorf("refusing to offer a nil carriage for chat output")
	}
	if err := q.Outputs.Offer(carriage); err != nil {
		if errors.Is(err, queue.ErrQueueIsFull) {
			return ErrQueueFull
		}
		return fmt.Errorf("failed to offer response to output queue: %w", err)
	}
	log.WithInt64("chatID", carriage.ChatID).Debug("response submitted to output queue")
	return nil
}

// deliver hands a completed carriage to the chat's output path. The
// MessageRuler runs its turns inside the actor's dispatch, so the actor
// injects its retaining retry here; a bare ruler without an actor falls
// back to a single attempt.
func (mr *MessageRuler) deliver(ctx context.Context, carriage *models.Carriage) error {
	if mr.offer != nil {
		return mr.offer(ctx, carriage)
	}
	return offerOnce(mr.queue, carriage)
}

// offerWithRetry offers the carriage, retrying on the translated full-queue
// error with capped, growing intervals while ctx lives. The actor stays
// serial, so per-chat ordering is preserved trivially: nothing else offers
// while this retry loop runs. The retained carriage is offered
// byte-identically on every attempt - it is never rebuilt or mutated.
func (a *actor) offerWithRetry(ctx context.Context, carriage *models.Carriage) error {
	interval := outputRetryInitialInterval
	a.pendingOutput = true
	defer func() { a.pendingOutput = false }()
	for {
		if err := ctx.Err(); err != nil {
			logOutputDrop(a.chatID, err)
			return err
		}
		err := offerOnce(a.queue, carriage)
		if err == nil {
			return nil
		}
		if !errors.Is(err, ErrQueueFull) {
			return fmt.Errorf("failed to offer response to output queue for chat %d: %w", a.chatID, err)
		}
		logOutputStall(a.chatID, interval)
		select {
		case <-ctx.Done():
			logOutputDrop(a.chatID, ctx.Err())
			return ctx.Err()
		case <-time.After(interval):
		}
		interval = min(interval*2, outputRetryMaxInterval)
	}
}

// offerCronAnswer completes a MsgTypeCron turn: run the per-turn resets, then
// either suppress (log + skip Offer) when the answer is the sentinel, or Offer
// the answer as before. Suppression is part of the silent-output feature; see
// features/silent-output/spec/spec.md (FR-2, FR-6).
func (mr *MessageRuler) offerCronAnswer(ctx context.Context, inCarriage, answerCarriage *models.Carriage) error {
	// Thread-safe atomic reset of accumulation limit
	atomic.StoreInt64(mr.accumulationLim, maxWordAccumulation)
	*mr.lastAnswer = time.Now()
	if isSilentAnswer(answerCarriage) {
		log.WithInt64("chatID", mr.chatID).
			WithString("msgType", string(inCarriage.MsgType)).
			Info("output suppressed: sentinel answer")
		return nil
	}
	return mr.deliver(ctx, answerCarriage)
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

	offerErr := mr.deliver(ctx, reply)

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
func (mr *MessageRuler) sendSummaryAnswer(ctx context.Context, sumAnswer *models.Carriage) error {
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
	if err := mr.sendResponseToQueue(ctx, sumAnswer); err != nil {
		log.WithError(err).
			WithInt64("chatID", mr.chatID).
			Error("failed to send response to queue")
		return fmt.Errorf("failed to send response to queue for chat %d: %w", mr.chatID, err)
	}
	return nil
}

// sendResponseToQueue sends a response carriage to the Outputs queue
func (mr *MessageRuler) sendResponseToQueue(ctx context.Context, carriage *models.Carriage) error {
	if err := mr.deliver(ctx, carriage); err != nil {
		return err
	}

	log.WithInt64("chatID", carriage.ChatID).Debug("response offered to output queue")
	return nil
}

// rearmTimer stops and drains t, then rearms it with the policy's next
// interval. Drain is mandatory: Stop returns false when the timer already
// fired and its value is still buffered, and a stale value would make the
// next select case fire immediately.
func rearmTimer(t *time.Timer, b *backoff.ExponentialBackOff) {
	if !t.Stop() {
		select {
		case <-t.C:
		default:
		}
	}
	t.Reset(b.NextBackOff())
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
	// The expiry clock reads stored timestamps, so the read durably
	// normalizes legacy timestamp-less records first (arrival time
	// assigned once, persisted at the same identity). A repository without
	// this capability is a hard error, not a degraded fallback: silently
	// reading unnormalized records would make every legacy record look
	// expired on every check. Spawn recovery has already run by the time
	// any check executes, so a committed acknowledgment intent cannot be
	// invalidated or consumed here.
	normalizer, ok := ctxBucket.(accumulationNormalizer)
	if !ok {
		return fmt.Errorf("accumulation storage for chat %d lacks timestamp-normalizing reads: cannot evaluate expiry", mr.chatID)
	}
	keyed, err := normalizer.GetCurrentContextWithNormalizedTimestamps("accumulation", time.Now())
	if err != nil {
		log.WithError(err).
			WithInt64("chatID", mr.chatID).
			Error("failed to get accumulation context")
		return fmt.Errorf("failed to get accumulation context for chat %d: %w", mr.chatID, err)
	}
	accumulated := make([]*models.Message, 0, len(keyed))
	for _, km := range keyed {
		accumulated = append(accumulated, km.Msg)
	}

	if len(accumulated) == 0 {
		return nil
	}

	for _, v := range accumulated {
		w := messageWords(v.StringWithoutInstructions())
		wordcount.Add(int64(w))
	}

	handler, err := resolveHandler()
	if err != nil {
		return err
	}

	curWordcount := wordcount.Load()
	log.Debugf("accumulation context word count: %d", curWordcount)
	currentLimit := atomic.LoadInt64(mr.accumulationLim)
	if curWordcount < currentLimit {
		if time.Since(*mr.lastAnswer) > accumulationDebounce {
			// Thread-safe atomic decrement with minimum bound
			newLimit := max(currentLimit-accumulationThresholdDecrement, minWordAccumulation)
			atomic.StoreInt64(mr.accumulationLim, newLimit)
		}

		oldest, ok, err := oldestAccumulation(accumulated)
		if err != nil {
			// Unparseable expiry metadata is observable damage: retain the
			// records and surface the error rather than expiring on a
			// guess.
			return fmt.Errorf("invalid accumulation expiry metadata for chat %d: %w", mr.chatID, err)
		}
		if ok && time.Since(oldest) > accumulationFlushInterval {
			if err := mr.cleanupAccumulation(ctx, handler); err != nil {
				// Cleanup failed: records stay intact and the next check
				// retries. Surfacing beats silently re-deciding expiry on
				// stale data.
				log.WithInt64("chatID", mr.chatID).
					WithError(err).
					Error("accumulation cleanup failed; records retained for retry")
				return err
			}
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
	mr.turnDispatched = true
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
	if err := mr.sendSummaryAnswer(ctx, sumAnswer); err != nil {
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

// accumulationNormalizer is the structural storage capability the expiry
// clock needs: a durable read that assigns arrival timestamps to legacy
// records once, in the same transaction, at the same identity.
type accumulationNormalizer interface {
	GetCurrentContextWithNormalizedTimestamps(prefix string, arrival time.Time) ([]bboltstor.KeyedMessage, error)
}

// oldestAccumulation returns the oldest stored record timestamp, parsing
// RFC1123Z after durable normalization, plus the legacy RFC3339 stamps
// older synthetic delivery carriages persisted. Records with an empty
// timestamp never authorize expiry (normalization assigns them before this
// runs, and a skipped empty simply cannot be old). An unparseable NONEMPTY
// timestamp is an observable error: the records are retained, never cleaned
// up on a guess. The oldest parsed time is chosen independent of record
// order.
func oldestAccumulation(records []*models.Message) (time.Time, bool, error) {
	var oldest time.Time
	found := false
	for _, msg := range records {
		if msg == nil {
			continue
		}
		if msg.Timestamp == "" {
			continue
		}
		ts, err := parseAccumulationTimestamp(msg.Timestamp)
		if err != nil {
			return time.Time{}, false, fmt.Errorf("record timestamp %q is neither RFC1123Z nor legacy RFC3339: %w", msg.Timestamp, err)
		}
		if !found || ts.Before(oldest) {
			oldest = ts
			found = true
		}
	}
	return oldest, found, nil
}

// parseAccumulationTimestamp parses canonical RFC1123Z stamps and accepts
// the legacy RFC3339 stamps already persisted in accumulation buckets.
func parseAccumulationTimestamp(raw string) (time.Time, error) {
	ts, err := time.Parse(time.RFC1123Z, raw)
	if err == nil {
		return ts, nil
	}
	if legacy, legacyErr := time.Parse(time.RFC3339, raw); legacyErr == nil {
		return legacy, nil
	}
	return time.Time{}, err
}

// cleanupAccumulation clears the accumulated records through the injected
// seam. The storage cleanup is one atomic transaction, so a reported error
// means the records were never removed - intact by construction.
func (mr *MessageRuler) cleanupAccumulation(ctx context.Context, handler chatHandler) error {
	return handler.CleanupAccumulation(ctx, mr.chatID)
}

// rootCause unwraps the error chain to its deepest cause. The handler path
// wraps with %w via fmt.Errorf, so a plain Unwrap loop suffices; a joined
// error stops the loop and is shown as-is (graceful, never fails).
func rootCause(err error) error {
	for {
		unwrapped := errors.Unwrap(err)
		if unwrapped == nil {
			return err
		}
		err = unwrapped
	}
}

// offerFailureReply builds the failure carriage for a reply/mention turn
// whose handler failed. A non-nil cause embeds its root cause in the
// user-visible text; a nil cause (the defensive nil-carriage path, where no
// error object exists) falls back to the generic text. ReplyTo is preserved
// so the failure lands as a reply to the triggering message.
func (mr *MessageRuler) offerFailureReply(ctx context.Context, trigger *models.Carriage, cause error) error {
	text := genericFailureReplyText
	if cause != nil {
		text = fmt.Sprintf(failureReplyWithCauseFormat, rootCause(cause))
	}
	reply := &models.Carriage{
		ChatID:    mr.chatID,
		ReplyTo:   trigger.ReplyTo,
		MsgType:   models.MsgTypeReplyResponse,
		Recipient: trigger.Recipient,
		Msg:       models.NewMessage(true, 0, "", "assistant", text, "", ""),
	}
	return mr.deliver(ctx, reply)
}
