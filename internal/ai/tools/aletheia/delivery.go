package aletheia

import (
	"fmt"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	solver "github.com/hornwind/tg-harness/pkg/aletheia"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	deliveryUsername = "agent_aletheia"
	deliveryRole     = "user" // MsgTypeReply carriages are consumed by user-role reply handling.

	timeoutFailureText      = "Aletheia timed out before completing the request; please try again or narrow the problem."
	genericFailureText      = "Aletheia could not complete the request because of an internal error; please try again later."
	fallbackExplanationText = "Aletheia finished without providing an explanation."

	verificationFormat = "Verification (%s): %s"
)

// DeliverySink accepts a terminal carriage for a chat. Production offers to
// the chat Inputs queue non-blockingly; tests record or refuse.
type DeliverySink interface {
	Offer(chatID int64, carriage *models.Carriage) error
}

type terminalMessage struct {
	text          string
	msgType       models.MsgType
	errorCategory string // empty for domain outcomes; safe category for technical failures
}

// mapOutcome maps one finished job to the single terminal message it delivers.
func mapOutcome(outcome jobOutcome) terminalMessage {
	if outcome.Err != nil {
		if outcome.TimedOut {
			return terminalMessage{
				text:          timeoutFailureText,
				msgType:       models.MsgTypeIntervalResponse,
				errorCategory: "timeout",
			}
		}
		return terminalMessage{
			text:          genericFailureText,
			msgType:       models.MsgTypeIntervalResponse,
			errorCategory: lightweight.SafeErrorCategory(outcome.Err),
		}
	}

	result := outcome.Result
	if outcome.Mode == modeVerify {
		switch result.Status {
		case solver.Approved, solver.Rejected, solver.Inconclusive:
			if result.Verification == nil || strings.TrimSpace(string(result.Verification.Verdict)) == "" {
				return terminalMessage{
					text:          genericFailureText,
					msgType:       models.MsgTypeIntervalResponse,
					errorCategory: "missing_verification",
				}
			}
			return terminalMessage{
				text:    fmt.Sprintf(verificationFormat, result.Verification.Verdict, result.Verification.Feedback),
				msgType: models.MsgTypeReply,
			}
		}
	} else if result.Status == solver.Approved {
		if result.Candidate == nil || strings.TrimSpace(result.Candidate.Content) == "" {
			return terminalMessage{
				text:          genericFailureText,
				msgType:       models.MsgTypeIntervalResponse,
				errorCategory: "missing_candidate",
			}
		}
		return terminalMessage{
			text:    result.Candidate.Content,
			msgType: models.MsgTypeReply,
		}
	}

	switch result.Status {
	case solver.Unsolved, solver.Inconclusive, solver.Rejected, solver.Exhausted:
		if strings.TrimSpace(result.Explanation) != "" {
			return terminalMessage{
				text:    result.Explanation,
				msgType: models.MsgTypeReply,
			}
		}
		return terminalMessage{
			text:    fallbackExplanationText,
			msgType: models.MsgTypeReply,
		}
	}

	return terminalMessage{
		text:          genericFailureText,
		msgType:       models.MsgTypeIntervalResponse,
		errorCategory: "unknown_status",
	}
}

// newCarriage builds the terminal carriage with fixed identity and RFC1123Z
// timestamp and no footer, reasoning, instructions, or related message.
func newCarriage(chatID int64, message terminalMessage) *models.Carriage {
	return &models.Carriage{
		ChatID: chatID,
		Msg: &models.Message{
			Username:  deliveryUsername,
			Role:      deliveryRole,
			Text:      message.text,
			Timestamp: time.Now().Format(time.RFC1123Z),
		},
		MsgType: message.msgType,
	}
}

type queueSink struct {
	queues *queuepool.QueuePool
}

func NewQueueSink(queues *queuepool.QueuePool) DeliverySink {
	return queueSink{queues: queues}
}

func (s queueSink) Offer(chatID int64, carriage *models.Carriage) error {
	return s.queues.GetChatQueue(chatID).Inputs.Offer(carriage)
}

// deliverOutcome maps one finished job, logs its outcome, and offers at most
// one carriage through the owner's gate and the sink.
func deliverOutcome(outcome jobOutcome, gate deliveryGate, sink DeliverySink) {
	message := mapOutcome(outcome)
	logJobOutcome(outcome, message)
	carriage := newCarriage(outcome.ChatID, message)

	delivered, offerErr := gate.TryDeliver(func() error {
		return sink.Offer(outcome.ChatID, carriage)
	})
	if !delivered {
		logDeliveryDrop(outcome)
		return
	}
	if offerErr != nil {
		logOfferFailure(outcome, offerErr)
	}
}

func logJobOutcome(outcome jobOutcome, message terminalMessage) {
	logger := logging.GetLogger()
	if logger == nil || logger.SugaredLogger == nil {
		return
	}
	entry := logger.WithString("component", "aletheia").
		WithInt64("chat_id", outcome.ChatID).
		WithString("request_id", outcome.RequestID).
		WithString("mode", outcome.Mode.String()).
		WithString("status", string(outcome.Result.Status)).
		WithInt("steps", outcome.Result.Steps).
		WithInt64("duration_ms", outcome.Duration.Milliseconds())
	if message.errorCategory != "" {
		entry.WithString("error_category", message.errorCategory).Error("aletheia job failed")
		return
	}
	entry.Info("aletheia job completed")
}

func logDeliveryDrop(outcome jobOutcome) {
	logger := logging.GetLogger()
	if logger == nil || logger.SugaredLogger == nil {
		return
	}
	logger.WithString("component", "aletheia").
		WithInt64("chat_id", outcome.ChatID).
		WithString("request_id", outcome.RequestID).
		Info("aletheia terminal message dropped because delivery is closed")
}

func logOfferFailure(outcome jobOutcome, offerErr error) {
	logger := logging.GetLogger()
	if logger == nil || logger.SugaredLogger == nil {
		return
	}
	logger.WithString("component", "aletheia").
		WithInt64("chat_id", outcome.ChatID).
		WithString("request_id", outcome.RequestID).
		WithString("error_category", lightweight.SafeErrorCategory(offerErr)).
		Error("aletheia terminal message offer failed; message dropped")
}
