package aletheia

import (
	"context"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	solver "github.com/hornwind/tg-harness/pkg/aletheia"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

type recordingSink struct {
	offers   []recordedOffer
	offerErr error
}

type recordedOffer struct {
	chatID   int64
	carriage *models.Carriage
}

func (s *recordingSink) Offer(chatID int64, carriage *models.Carriage) error {
	s.offers = append(s.offers, recordedOffer{chatID: chatID, carriage: carriage})
	return s.offerErr
}

type fakeDeliveryGate struct {
	open  bool
	calls int
}

func (g *fakeDeliveryGate) TryDeliver(offer func() error) (bool, error) {
	g.calls++
	if !g.open {
		return false, nil
	}
	return true, offer()
}

// probeSink counts calls and keeps the last error while delegating to the
// wrapped sink.
type probeSink struct {
	inner DeliverySink
	calls int
	err   error
}

func (s *probeSink) Offer(chatID int64, carriage *models.Carriage) error {
	s.calls++
	s.err = s.inner.Offer(chatID, carriage)
	return s.err
}

// captureLogs swaps logging.GetLogger().SugaredLogger for an observer and
// restores it in t.Cleanup. Tests using it do not call t.Parallel.
func captureLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, logs := observer.New(zapcore.DebugLevel)
	logger := logging.GetLogger()
	original := logger.SugaredLogger
	logger.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() {
		logger.SugaredLogger = original
	})
	return logs
}

var baseSentinels = []string{
	"_[Aletheia:",
	"attempts",
	"PROVIDER-SECRET",
	"/secret/archive",
	"PRIVATE-REASONING",
}

func assertNoSentinels(t *testing.T, text string, extra ...string) {
	t.Helper()
	for _, sentinel := range baseSentinels {
		assert.NotContains(t, text, sentinel)
	}
	for _, sentinel := range extra {
		assert.NotContains(t, text, sentinel)
	}
}

func assertLogsNoSentinels(t *testing.T, logs *observer.ObservedLogs, extra ...string) {
	t.Helper()
	for _, entry := range logs.All() {
		rendered := fmt.Sprintf("%s %v", entry.Message, entry.ContextMap())
		assertNoSentinels(t, rendered, extra...)
	}
}

func requireLogEntry(t *testing.T, logs *observer.ObservedLogs, level zapcore.Level, message string) observer.LoggedEntry {
	t.Helper()
	entries := logs.FilterMessage(message).All()
	require.Len(t, entries, 1)
	assert.Equal(t, level, entries[0].Level)
	return entries[0]
}

func assertLogFields(t *testing.T, entry observer.LoggedEntry, want map[string]any) {
	t.Helper()
	fields := entry.ContextMap()
	for key, value := range want {
		assert.Equal(t, value, fields[key], "field %s", key)
	}
}

func approvedSolveResult() solver.Result {
	return solver.Result{
		Status:    solver.Approved,
		Candidate: &solver.Candidate{Content: "ANSWER-BODY"},
	}
}

type customTimeoutError struct{}

func (customTimeoutError) Error() string { return "custom timeout error" }
func (customTimeoutError) Timeout() bool { return true }

func TestMapOutcome_Errors(t *testing.T) {
	secretErr := errors.New("PROVIDER-SECRET-ERROR /secret/archive/path PRIVATE-REASONING")
	wrappedDeadline := fmt.Errorf("aletheia: run failed: %w", context.DeadlineExceeded)
	populated := solver.Result{
		Status:       solver.Approved,
		Candidate:    &solver.Candidate{Content: "DRAFT-MARKER"},
		Verification: &solver.Verification{Verdict: solver.Approve, Feedback: "PRIVATE-REASONING"},
		Explanation:  "PRIVATE-REASONING",
	}

	timeoutCases := []struct {
		name string
		err  error
	}{
		{name: "deadline exceeded", err: context.DeadlineExceeded},
		{name: "wrapped deadline exceeded", err: wrappedDeadline},
		{name: "pool task timeout", err: agentpool.ErrTaskTimeout},
		{name: "wrapped pool task timeout", err: fmt.Errorf("pool: %w", agentpool.ErrTaskTimeout)},
	}
	for _, tc := range timeoutCases {
		t.Run(fmt.Sprintf("timed out %s", tc.name), func(t *testing.T) {
			got := mapOutcome(jobOutcome{Err: tc.err, TimedOut: true})
			assert.Equal(t, timeoutFailureText, got.text)
			assert.Equal(t, models.MsgTypeIntervalResponse, got.msgType)
			assert.Equal(t, "timeout", got.errorCategory)
			assertNoSentinels(t, got.text, "DRAFT-MARKER")
		})
	}

	genericCases := []struct {
		name string
		err  error
	}{
		{name: "provider error", err: secretErr},
		{name: "wrapped deadline exceeded", err: wrappedDeadline},
		{name: "pool task timeout", err: agentpool.ErrTaskTimeout},
		{name: "context canceled", err: context.Canceled},
	}
	for _, tc := range genericCases {
		t.Run(fmt.Sprintf("live context %s", tc.name), func(t *testing.T) {
			got := mapOutcome(jobOutcome{Err: tc.err, TimedOut: false})
			assert.Equal(t, genericFailureText, got.text)
			assert.Equal(t, models.MsgTypeIntervalResponse, got.msgType)
			assert.Equal(t, lightweight.SafeErrorCategory(tc.err), got.errorCategory)
			assertNoSentinels(t, got.text, "DRAFT-MARKER")
		})
	}

	t.Run("wrapped deadline keeps log category timeout", func(t *testing.T) {
		got := mapOutcome(jobOutcome{Err: wrappedDeadline, TimedOut: false})
		assert.Equal(t, genericFailureText, got.text)
		assert.Equal(t, "timeout", got.errorCategory)
	})

	t.Run("error wins over populated result", func(t *testing.T) {
		got := mapOutcome(jobOutcome{Err: secretErr, TimedOut: false, Result: populated})
		assert.Equal(t, genericFailureText, got.text)
		assert.Equal(t, models.MsgTypeIntervalResponse, got.msgType)
		assertNoSentinels(t, got.text, "DRAFT-MARKER")

		timedOut := mapOutcome(jobOutcome{Err: context.DeadlineExceeded, TimedOut: true, Result: populated})
		assert.Equal(t, timeoutFailureText, timedOut.text)
		assert.Equal(t, models.MsgTypeIntervalResponse, timedOut.msgType)
		assertNoSentinels(t, timedOut.text, "DRAFT-MARKER")
	})
}

func TestMapOutcome_Solve(t *testing.T) {
	tests := []struct {
		name         string
		result       solver.Result
		wantText     string
		wantType     models.MsgType
		wantCategory string
	}{
		{
			name:     "approved candidate verbatim",
			result:   solver.Result{Status: solver.Approved, Candidate: &solver.Candidate{Content: "ANSWER-BODY"}},
			wantText: "ANSWER-BODY",
			wantType: models.MsgTypeReply,
		},
		{
			name:         "approved nil candidate",
			result:       solver.Result{Status: solver.Approved},
			wantText:     genericFailureText,
			wantType:     models.MsgTypeIntervalResponse,
			wantCategory: "missing_candidate",
		},
		{
			name:         "approved blank candidate",
			result:       solver.Result{Status: solver.Approved, Candidate: &solver.Candidate{Content: "   "}},
			wantText:     genericFailureText,
			wantType:     models.MsgTypeIntervalResponse,
			wantCategory: "missing_candidate",
		},
		{
			name:     "unsolved explanation verbatim",
			result:   solver.Result{Status: solver.Unsolved, Explanation: "cannot solve"},
			wantText: "cannot solve",
			wantType: models.MsgTypeReply,
		},
		{
			name:     "inconclusive blank explanation falls back",
			result:   solver.Result{Status: solver.Inconclusive},
			wantText: fallbackExplanationText,
			wantType: models.MsgTypeReply,
		},
		{
			name:     "inconclusive explanation verbatim",
			result:   solver.Result{Status: solver.Inconclusive, Explanation: "not enough information"},
			wantText: "not enough information",
			wantType: models.MsgTypeReply,
		},
		{
			name:     "rejected blank explanation falls back",
			result:   solver.Result{Status: solver.Rejected},
			wantText: fallbackExplanationText,
			wantType: models.MsgTypeReply,
		},
		{
			name:     "exhausted explanation verbatim",
			result:   solver.Result{Status: solver.Exhausted, Explanation: "step limit reached"},
			wantText: "step limit reached",
			wantType: models.MsgTypeReply,
		},
		{
			name: "exhausted candidate draft excluded",
			result: solver.Result{
				Status:      solver.Exhausted,
				Candidate:   &solver.Candidate{Content: "DRAFT-MARKER"},
				Explanation: "step limit reached",
			},
			wantText: "step limit reached",
			wantType: models.MsgTypeReply,
		},
		{
			name:         "empty status",
			result:       solver.Result{},
			wantText:     genericFailureText,
			wantType:     models.MsgTypeIntervalResponse,
			wantCategory: "unknown_status",
		},
		{
			name:         "unknown status ignores explanation",
			result:       solver.Result{Status: solver.Status("mystery"), Explanation: "should not be delivered"},
			wantText:     genericFailureText,
			wantType:     models.MsgTypeIntervalResponse,
			wantCategory: "unknown_status",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := mapOutcome(jobOutcome{Mode: modeSolve, Result: tt.result})
			assert.Equal(t, tt.wantText, got.text)
			assert.Equal(t, tt.wantType, got.msgType)
			assert.Equal(t, tt.wantCategory, got.errorCategory)
			assert.NotEmpty(t, got.text)
		})
	}
}

func TestMapOutcome_Verify(t *testing.T) {
	tests := []struct {
		name         string
		result       solver.Result
		wantText     string
		wantType     models.MsgType
		wantCategory string
		excludeDraft bool
	}{
		{
			name: "approved renders verdict feedback",
			result: solver.Result{
				Status:       solver.Approved,
				Candidate:    &solver.Candidate{Content: "DRAFT-MARKER"},
				Verification: &solver.Verification{Verdict: solver.Approve, Feedback: "checks passed"},
			},
			wantText:     "Verification (approve): checks passed",
			wantType:     models.MsgTypeReply,
			excludeDraft: true,
		},
		{
			name: "rejected revise renders verdict",
			result: solver.Result{
				Status:       solver.Rejected,
				Verification: &solver.Verification{Verdict: solver.Revise, Feedback: "fix step"},
			},
			wantText: "Verification (revise): fix step",
			wantType: models.MsgTypeReply,
		},
		{
			name: "rejected restart renders verdict",
			result: solver.Result{
				Status:       solver.Rejected,
				Verification: &solver.Verification{Verdict: solver.Restart, Feedback: "new approach"},
			},
			wantText: "Verification (restart): new approach",
			wantType: models.MsgTypeReply,
		},
		{
			name: "inconclusive renders verdict",
			result: solver.Result{
				Status:       solver.Inconclusive,
				Verification: &solver.Verification{Verdict: solver.InconclusiveVerdict, Feedback: "unclear"},
			},
			wantText: "Verification (inconclusive): unclear",
			wantType: models.MsgTypeReply,
		},
		{
			name: "missing verification",
			result: solver.Result{
				Status:    solver.Approved,
				Candidate: &solver.Candidate{Content: "DRAFT-MARKER"},
			},
			wantText:     genericFailureText,
			wantType:     models.MsgTypeIntervalResponse,
			wantCategory: "missing_verification",
			excludeDraft: true,
		},
		{
			name: "empty verdict",
			result: solver.Result{
				Status:       solver.Rejected,
				Verification: &solver.Verification{Feedback: "fix step"},
			},
			wantText:     genericFailureText,
			wantType:     models.MsgTypeIntervalResponse,
			wantCategory: "missing_verification",
		},
		{
			name: "blank verdict",
			result: solver.Result{
				Status:       solver.Inconclusive,
				Verification: &solver.Verification{Verdict: solver.Verdict("   "), Feedback: "unclear"},
			},
			wantText:     genericFailureText,
			wantType:     models.MsgTypeIntervalResponse,
			wantCategory: "missing_verification",
		},
		{
			name:     "unsolved explanation verbatim",
			result:   solver.Result{Status: solver.Unsolved, Explanation: "cannot solve"},
			wantText: "cannot solve",
			wantType: models.MsgTypeReply,
		},
		{
			name:     "exhausted blank explanation falls back",
			result:   solver.Result{Status: solver.Exhausted},
			wantText: fallbackExplanationText,
			wantType: models.MsgTypeReply,
		},
		{
			name:         "empty status",
			result:       solver.Result{},
			wantText:     genericFailureText,
			wantType:     models.MsgTypeIntervalResponse,
			wantCategory: "unknown_status",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := mapOutcome(jobOutcome{Mode: modeVerify, Result: tt.result})
			assert.Equal(t, tt.wantText, got.text)
			assert.Equal(t, tt.wantType, got.msgType)
			assert.Equal(t, tt.wantCategory, got.errorCategory)
			assert.NotEmpty(t, got.text)
			if tt.excludeDraft {
				assert.NotContains(t, got.text, "DRAFT-MARKER")
			}
		})
	}
}

func TestMapOutcome_TimeoutFlagOnly(t *testing.T) {
	deadline := context.DeadlineExceeded
	wrappedDeadline := fmt.Errorf("provider call failed: %w", context.DeadlineExceeded)
	require.Equal(t, "timeout", lightweight.SafeErrorCategory(customTimeoutError{}))

	t.Run("timed out flag selects timeout text", func(t *testing.T) {
		for _, err := range []error{deadline, wrappedDeadline, agentpool.ErrTaskTimeout} {
			got := mapOutcome(jobOutcome{Err: err, TimedOut: true})
			assert.Equal(t, timeoutFailureText, got.text)
			assert.Equal(t, models.MsgTypeIntervalResponse, got.msgType)
			assert.Equal(t, "timeout", got.errorCategory)
		}
	})

	t.Run("live context takes generic text", func(t *testing.T) {
		errorsToCheck := []error{
			deadline,
			wrappedDeadline,
			agentpool.ErrTaskTimeout,
			customTimeoutError{},
			context.Canceled,
			errors.New("boom"),
		}
		for _, err := range errorsToCheck {
			got := mapOutcome(jobOutcome{Err: err, TimedOut: false})
			assert.Equal(t, genericFailureText, got.text)
			assert.Equal(t, models.MsgTypeIntervalResponse, got.msgType)
			assert.Equal(t, lightweight.SafeErrorCategory(err), got.errorCategory)
		}
	})

	t.Run("timed out without error maps from result", func(t *testing.T) {
		got := mapOutcome(jobOutcome{
			Mode:     modeSolve,
			TimedOut: true,
			Result:   approvedSolveResult(),
		})
		assert.Equal(t, "ANSWER-BODY", got.text)
		assert.Equal(t, models.MsgTypeReply, got.msgType)
		assert.Empty(t, got.errorCategory)
	})
}

func TestMapOutcome_ForbiddenSentinels(t *testing.T) {
	sentinelErr := errors.New("PROVIDER-SECRET /secret/archive/path PRIVATE-REASONING")
	populated := solver.Result{
		Status:       solver.Approved,
		Candidate:    &solver.Candidate{Content: "DRAFT-MARKER"},
		Verification: &solver.Verification{Verdict: solver.Approve, Feedback: "PRIVATE-REASONING"},
		Explanation:  "PRIVATE-REASONING",
	}

	cases := []struct {
		name       string
		outcome    jobOutcome
		allowDraft bool
	}{
		{
			name:    "error timeout",
			outcome: jobOutcome{Mode: modeSolve, Err: sentinelErr, TimedOut: true, Result: populated},
		},
		{
			name:    "error generic",
			outcome: jobOutcome{Mode: modeSolve, Err: sentinelErr, Result: populated},
		},
		{
			name: "verify approved",
			outcome: jobOutcome{Mode: modeVerify, Result: solver.Result{
				Status:       solver.Approved,
				Candidate:    &solver.Candidate{Content: "DRAFT-MARKER"},
				Verification: &solver.Verification{Verdict: solver.Approve, Feedback: "checks passed"},
			}},
		},
		{
			name: "verify approved missing verification",
			outcome: jobOutcome{Mode: modeVerify, Result: solver.Result{
				Status:    solver.Approved,
				Candidate: &solver.Candidate{Content: "DRAFT-MARKER"},
			}},
		},
		{
			name: "solve approved",
			outcome: jobOutcome{Mode: modeSolve, Result: solver.Result{
				Status:    solver.Approved,
				Candidate: &solver.Candidate{Content: "DRAFT-MARKER"},
			}},
			allowDraft: true,
		},
		{
			name: "solve missing candidate",
			outcome: jobOutcome{Mode: modeSolve, Result: solver.Result{
				Status:       solver.Approved,
				Verification: &solver.Verification{Verdict: solver.Approve, Feedback: "PRIVATE-REASONING"},
			}},
		},
		{
			name: "solve unsolved explanation",
			outcome: jobOutcome{Mode: modeSolve, Result: solver.Result{
				Status:      solver.Unsolved,
				Explanation: "cannot solve",
			}},
		},
		{
			name:    "solve inconclusive fallback",
			outcome: jobOutcome{Mode: modeSolve, Result: solver.Result{Status: solver.Inconclusive}},
		},
		{
			name:    "solve rejected fallback",
			outcome: jobOutcome{Mode: modeSolve, Result: solver.Result{Status: solver.Rejected}},
		},
		{
			name: "solve exhausted with draft",
			outcome: jobOutcome{Mode: modeSolve, Result: solver.Result{
				Status:      solver.Exhausted,
				Candidate:   &solver.Candidate{Content: "DRAFT-MARKER"},
				Explanation: "step limit reached",
			}},
		},
		{
			name: "unknown status",
			outcome: jobOutcome{Mode: modeSolve, Result: solver.Result{
				Status:      solver.Status("mystery"),
				Candidate:   &solver.Candidate{Content: "DRAFT-MARKER"},
				Explanation: "PRIVATE-REASONING",
			}},
		},
		{
			name:    "empty status",
			outcome: jobOutcome{Mode: modeSolve},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := mapOutcome(tc.outcome)
			assert.NotEmpty(t, got.text)
			assert.True(t, got.msgType == models.MsgTypeReply || got.msgType == models.MsgTypeIntervalResponse)
			if tc.allowDraft {
				assert.Equal(t, "DRAFT-MARKER", got.text)
				assertNoSentinels(t, got.text)
			} else {
				assertNoSentinels(t, got.text, "DRAFT-MARKER")
			}
		})
	}
}

func TestNewCarriage_IdentityAndTimestamp(t *testing.T) {
	for _, tc := range []struct {
		name    string
		msgType models.MsgType
	}{
		{name: "reply", msgType: models.MsgTypeReply},
		{name: "interval response", msgType: models.MsgTypeIntervalResponse},
	} {
		t.Run(tc.name, func(t *testing.T) {
			carriage := newCarriage(42, terminalMessage{text: "hello", msgType: tc.msgType})
			assert.Equal(t, int64(42), carriage.ChatID)
			require.NotNil(t, carriage.Msg)
			assert.Equal(t, "agent_aletheia", carriage.Msg.Username)
			assert.Equal(t, "assistant", carriage.Msg.Role)
			assert.Equal(t, "hello", carriage.Msg.Text)
			assert.Equal(t, tc.msgType, carriage.MsgType)
			_, err := time.Parse(time.RFC1123Z, carriage.Msg.Timestamp)
			require.NoError(t, err)

			assert.Empty(t, carriage.Msg.Instructions)
			assert.Empty(t, carriage.Msg.RelatedMsg)
			assert.Empty(t, carriage.Msg.ReasoningContent)
			assert.Zero(t, carriage.Msg.ID)
			assert.Zero(t, carriage.ReplyTo)
			assert.Empty(t, carriage.Recipient)
			assert.Empty(t, carriage.Images)
			assert.Empty(t, carriage.StickerFileID)
			assert.Empty(t, carriage.Files)
			assert.Nil(t, carriage.Sticker)
			assert.Nil(t, carriage.RelatedSticker)
		})
	}
}

func TestNewQueueSink_OffersToInputsNonBlocking(t *testing.T) {
	inputs := queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(1))
	outputs := queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(1))
	pool := &queuepool.QueuePool{
		ChatQueues: map[int64]*queuepool.ChatQueue{
			7: &queuepool.ChatQueue{Inputs: inputs, Outputs: outputs},
		},
	}
	sink := NewQueueSink(pool)
	assert.IsType(t, queueSink{}, sink)

	c1 := newCarriage(7, terminalMessage{text: "first", msgType: models.MsgTypeReply})
	c2 := newCarriage(7, terminalMessage{text: "second", msgType: models.MsgTypeReply})

	require.NoError(t, sink.Offer(7, c1))
	assert.Equal(t, 1, inputs.Size())
	assert.True(t, outputs.IsEmpty())
	peeked, err := inputs.Peek()
	require.NoError(t, err)
	assert.Same(t, c1, peeked)

	err = sink.Offer(7, c2)
	require.Error(t, err)
	assert.ErrorIs(t, err, queue.ErrQueueIsFull)
	assert.Equal(t, 1, inputs.Size())
	assert.True(t, outputs.IsEmpty())
	peeked, err = inputs.Peek()
	require.NoError(t, err)
	assert.Same(t, c1, peeked)
}

func TestDeliverOutcome_DeliversOnce(t *testing.T) {
	logs := captureLogs(t)
	gate := &fakeDeliveryGate{open: true}
	sink := &recordingSink{}
	result := approvedSolveResult()
	result.Steps = 3
	outcome := jobOutcome{
		ChatID:    42,
		RequestID: "req_42_1",
		Mode:      modeSolve,
		Result:    result,
		Duration:  1200 * time.Millisecond,
	}

	deliverOutcome(outcome, gate, sink)

	require.Len(t, sink.offers, 1)
	offer := sink.offers[0]
	assert.Equal(t, int64(42), offer.chatID)
	require.NotNil(t, offer.carriage)
	assert.Equal(t, int64(42), offer.carriage.ChatID)
	assert.Equal(t, "ANSWER-BODY", offer.carriage.Msg.Text)
	assert.Equal(t, models.MsgTypeReply, offer.carriage.MsgType)
	assert.Equal(t, deliveryUsername, offer.carriage.Msg.Username)
	assert.Equal(t, deliveryRole, offer.carriage.Msg.Role)
	assert.Equal(t, 1, gate.calls)

	entry := requireLogEntry(t, logs, zapcore.InfoLevel, "aletheia job completed")
	assertLogFields(t, entry, map[string]any{
		"component":   "aletheia",
		"chat_id":     int64(42),
		"request_id":  "req_42_1",
		"mode":        modeSolve.String(),
		"status":      "approved",
		"steps":       int64(3),
		"duration_ms": int64(1200),
	})
	assert.Equal(t, "solve", entry.ContextMap()["mode"])
	assert.Empty(t, logs.FilterMessage("aletheia job failed").All())
	assert.Empty(t, logs.FilterMessage("aletheia terminal message dropped because delivery is closed").All())
	assert.Empty(t, logs.FilterMessage("aletheia terminal message offer failed; message dropped").All())
}

func TestDeliverOutcome_GateClosedDrops(t *testing.T) {
	logs := captureLogs(t)
	gate := &fakeDeliveryGate{open: false}
	sink := &recordingSink{}
	outcome := jobOutcome{
		ChatID:    42,
		RequestID: "req_42_closed",
		Mode:      modeSolve,
		Result:    approvedSolveResult(),
	}

	deliverOutcome(outcome, gate, sink)

	assert.Empty(t, sink.offers)
	assert.Equal(t, 1, gate.calls)
	requireLogEntry(t, logs, zapcore.InfoLevel, "aletheia job completed")

	drop := requireLogEntry(t, logs, zapcore.InfoLevel, "aletheia terminal message dropped because delivery is closed")
	assertLogFields(t, drop, map[string]any{
		"component":  "aletheia",
		"chat_id":    int64(42),
		"request_id": "req_42_closed",
	})
	assert.Empty(t, logs.FilterMessage("aletheia terminal message offer failed; message dropped").All())
}

func TestDeliverOutcome_OfferFailureNoRetry(t *testing.T) {
	t.Run("sink error", func(t *testing.T) {
		logs := captureLogs(t)
		gate := &fakeDeliveryGate{open: true}
		offerErr := errors.New("OFFER-SECRET /secret/archive/path PRIVATE-REASONING")
		sink := &recordingSink{offerErr: offerErr}
		outcome := jobOutcome{
			ChatID:    42,
			RequestID: "req_42_offer",
			Mode:      modeSolve,
			Result:    approvedSolveResult(),
		}

		deliverOutcome(outcome, gate, sink)

		require.Len(t, sink.offers, 1)
		assert.Equal(t, 1, gate.calls)
		requireLogEntry(t, logs, zapcore.InfoLevel, "aletheia job completed")
		failure := requireLogEntry(t, logs, zapcore.ErrorLevel, "aletheia terminal message offer failed; message dropped")
		assertLogFields(t, failure, map[string]any{
			"component":      "aletheia",
			"chat_id":        int64(42),
			"request_id":     "req_42_offer",
			"error_category": lightweight.SafeErrorCategory(offerErr),
		})
		assertLogsNoSentinels(t, logs, "ANSWER-BODY", "OFFER-SECRET")
		assert.Empty(t, logs.FilterMessage("aletheia job failed").All())
	})

	t.Run("full queue", func(t *testing.T) {
		logs := captureLogs(t)
		inputs := queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(1))
		outputs := queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(1))
		filler := newCarriage(9, terminalMessage{text: "existing", msgType: models.MsgTypeReply})
		require.NoError(t, inputs.Offer(filler))
		pool := &queuepool.QueuePool{
			ChatQueues: map[int64]*queuepool.ChatQueue{
				9: &queuepool.ChatQueue{Inputs: inputs, Outputs: outputs},
			},
		}
		gate := &fakeDeliveryGate{open: true}
		sink := &probeSink{inner: NewQueueSink(pool)}
		outcome := jobOutcome{
			ChatID:    9,
			RequestID: "req_9_full",
			Mode:      modeSolve,
			Result:    approvedSolveResult(),
		}

		deliverOutcome(outcome, gate, sink)

		assert.Equal(t, 1, sink.calls)
		assert.ErrorIs(t, sink.err, queue.ErrQueueIsFull)
		assert.Equal(t, 1, gate.calls)
		assert.Equal(t, 1, inputs.Size())
		assert.True(t, outputs.IsEmpty())
		peeked, err := inputs.Peek()
		require.NoError(t, err)
		assert.Same(t, filler, peeked)
		requireLogEntry(t, logs, zapcore.InfoLevel, "aletheia job completed")
		failure := requireLogEntry(t, logs, zapcore.ErrorLevel, "aletheia terminal message offer failed; message dropped")
		assertLogFields(t, failure, map[string]any{
			"component":      "aletheia",
			"chat_id":        int64(9),
			"request_id":     "req_9_full",
			"error_category": lightweight.SafeErrorCategory(queue.ErrQueueIsFull),
		})
		assertLogsNoSentinels(t, logs, "ANSWER-BODY")
	})
}

func TestDeliverOutcome_LogsTechnicalError(t *testing.T) {
	t.Run("job timeout", func(t *testing.T) {
		logs := captureLogs(t)
		gate := &fakeDeliveryGate{open: true}
		sink := &recordingSink{}
		runErr := fmt.Errorf("aletheia: run failed: %w", context.DeadlineExceeded)
		outcome := jobOutcome{
			ChatID:    99,
			RequestID: "req_99_timeout",
			Mode:      modeVerify,
			Err:       runErr,
			TimedOut:  true,
			Result:    solver.Result{Steps: 2},
			Duration:  3 * time.Second,
		}

		deliverOutcome(outcome, gate, sink)

		require.Len(t, sink.offers, 1)
		carriage := sink.offers[0].carriage
		require.NotNil(t, carriage)
		require.NotNil(t, carriage.Msg)
		assert.Equal(t, timeoutFailureText, carriage.Msg.Text)
		assert.NotContains(t, carriage.Msg.Text, "run failed")
		assert.NotContains(t, carriage.Msg.Text, "DeadlineExceeded")
		assert.Equal(t, models.MsgTypeIntervalResponse, carriage.MsgType)
		assert.Equal(t, deliveryUsername, carriage.Msg.Username)
		assert.Equal(t, deliveryRole, carriage.Msg.Role)
		assert.Equal(t, int64(99), carriage.ChatID)
		_, err := time.Parse(time.RFC1123Z, carriage.Msg.Timestamp)
		require.NoError(t, err)

		failure := requireLogEntry(t, logs, zapcore.ErrorLevel, "aletheia job failed")
		assertLogFields(t, failure, map[string]any{
			"component":      "aletheia",
			"chat_id":        int64(99),
			"request_id":     "req_99_timeout",
			"mode":           modeVerify.String(),
			"status":         "",
			"steps":          int64(2),
			"duration_ms":    int64(3000),
			"error_category": "timeout",
		})
		assert.Equal(t, "verify", failure.ContextMap()["mode"])
		assert.Empty(t, logs.FilterMessage("aletheia job completed").All())
		assertLogsNoSentinels(t, logs, "run failed", "DeadlineExceeded")
	})

	t.Run("provider deadline while job context is live", func(t *testing.T) {
		logs := captureLogs(t)
		gate := &fakeDeliveryGate{open: true}
		sink := &recordingSink{}
		runErr := fmt.Errorf("aletheia: run failed: %w", context.DeadlineExceeded)
		outcome := jobOutcome{
			ChatID:    99,
			RequestID: "req_99_provider_timeout",
			Mode:      modeVerify,
			Err:       runErr,
			TimedOut:  false,
			Result:    solver.Result{Steps: 4},
			Duration:  2 * time.Second,
		}

		deliverOutcome(outcome, gate, sink)

		require.Len(t, sink.offers, 1)
		carriage := sink.offers[0].carriage
		require.NotNil(t, carriage)
		require.NotNil(t, carriage.Msg)
		assert.Equal(t, genericFailureText, carriage.Msg.Text)
		assert.NotEqual(t, timeoutFailureText, carriage.Msg.Text)
		assert.Equal(t, models.MsgTypeIntervalResponse, carriage.MsgType)

		failure := requireLogEntry(t, logs, zapcore.ErrorLevel, "aletheia job failed")
		assert.Equal(t, lightweight.SafeErrorCategory(runErr), failure.ContextMap()["error_category"])
		assert.Equal(t, "timeout", lightweight.SafeErrorCategory(runErr))
		assertLogsNoSentinels(t, logs, "run failed", "DeadlineExceeded")
	})
}

func TestDeliverOutcome_MissingCandidateSanitized(t *testing.T) {
	logs := captureLogs(t)
	gate := &fakeDeliveryGate{open: true}
	sink := &recordingSink{}
	outcome := jobOutcome{
		ChatID:    42,
		RequestID: "req_42_missing",
		Mode:      modeSolve,
		Result: solver.Result{
			Status:       solver.Approved,
			Verification: nil,
			Candidate:    nil,
		},
	}

	deliverOutcome(outcome, gate, sink)

	require.Len(t, sink.offers, 1)
	carriage := sink.offers[0].carriage
	require.NotNil(t, carriage)
	require.NotNil(t, carriage.Msg)
	assert.Equal(t, genericFailureText, carriage.Msg.Text)
	assert.NotEmpty(t, carriage.Msg.Text)
	assert.Equal(t, models.MsgTypeIntervalResponse, carriage.MsgType)

	failure := requireLogEntry(t, logs, zapcore.ErrorLevel, "aletheia job failed")
	assert.Equal(t, "missing_candidate", failure.ContextMap()["error_category"])
	assertLogsNoSentinels(t, logs, "ANSWER-BODY")
}

func TestDeliverOutcome_NilLoggerSafe(t *testing.T) {
	logger := logging.GetLogger()
	original := logger.SugaredLogger
	logger.SugaredLogger = nil
	t.Cleanup(func() {
		logger.SugaredLogger = original
	})

	t.Run("offers without panicking", func(t *testing.T) {
		gate := &fakeDeliveryGate{open: true}
		sink := &recordingSink{offerErr: errors.New("queue refused")}
		assert.NotPanics(t, func() {
			deliverOutcome(jobOutcome{
				ChatID:    5,
				RequestID: "req_5_nil",
				Mode:      modeSolve,
				Result:    approvedSolveResult(),
			}, gate, sink)
		})
		require.Len(t, sink.offers, 1)
		assert.Equal(t, "ANSWER-BODY", sink.offers[0].carriage.Msg.Text)
	})

	t.Run("closed gate drops without panicking", func(t *testing.T) {
		gate := &fakeDeliveryGate{open: false}
		sink := &recordingSink{}
		assert.NotPanics(t, func() {
			deliverOutcome(jobOutcome{
				ChatID:    5,
				RequestID: "req_5_nil_closed",
				Mode:      modeSolve,
				Result:    approvedSolveResult(),
			}, gate, sink)
		})
		assert.Empty(t, sink.offers)
	})
}
