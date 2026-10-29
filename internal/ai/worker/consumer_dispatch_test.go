package worker

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/adrianbrad/queue"
	"github.com/cenkalti/backoff/v5"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// A failed dispatch turn must not look completed: no nil output offer, no
// cooldown/limit reset, the error surfaces, and user-addressed turns get
// exactly one failure carriage embedding the error's root cause.

// withFakeHandler installs a consumer config carrying the fake handler for
// the duration of the test (save/restore like withNilConsumerConfig).
func withFakeHandler(t *testing.T, h chatHandler) {
	t.Helper()
	prev := GetConsumerConfig()
	SetConsumerConfig(&ConsumerConfig{Handler: h})
	t.Cleanup(func() { SetConsumerConfig(prev) })
}

// newDispatchMR builds a MessageRuler with one queued carriage and dirty
// reset state, so a reset (or its absence) is observable.
func newDispatchMR(t *testing.T, chatID int64, carriage *models.Carriage, fq *fakeQueue) *MessageRuler {
	t.Helper()
	lim := new(int64)
	*lim = minWordAccumulation // dirty: a success reset targets maxWordAccumulation
	la := new(time.Time)
	*la = time.Now().Add(-2 * time.Hour) // dirty: a success reset targets time.Now()
	return &MessageRuler{
		chatID:          chatID,
		accumulationLim: lim,
		lastAnswer:      la,
		triggerCh:       make(chan struct{}, 1),
		queue: &queuepool.ChatQueue{
			Inputs:  queue.NewBlocking([]*models.Carriage{carriage}, queue.WithCapacity(1)),
			Outputs: fq,
		},
	}
}

func dispatchCarriage(chatID int64, msgType models.MsgType) *models.Carriage {
	return &models.Carriage{
		MsgType:   msgType,
		ChatID:    chatID,
		Recipient: "rcpt",
		Msg:       models.NewMessage(false, 1, "tester", "user", "payload", "", ""),
	}
}

// Pin 1: a reply/mention handler failure offers exactly one failure
// carriage embedding the root cause, resets nothing, and surfaces the
// handler error.
func TestMsgRuler_ReplyFailure_NoResetNoNilOffer_CauseEmbeddedInReply(t *testing.T) {
	const chatID = int64(880210)
	injected := errors.New("backend exploded with internal detail")
	withFakeHandler(t, &fakeHandler{replyFunc: func(_ context.Context, _ int64, _ *models.Carriage) (*models.Carriage, error) {
		return nil, injected
	}})

	fq := &fakeQueue{}
	mr := newDispatchMR(t, chatID, dispatchCarriage(chatID, models.MsgTypeReply), fq)
	before := *mr.lastAnswer

	err := mr.msgRuler(t.Context())

	require.Error(t, err)
	assert.ErrorIs(t, err, injected, "the handler error must surface")

	assert.Equal(t, 1, fq.offers(), "exactly one offer: the failure carriage")
	require.Len(t, fq.offered, 1)
	got := fq.offered[0]
	assert.Equal(t, models.MsgTypeReplyResponse, got.MsgType)
	require.NotNil(t, got.Msg, "nil Msg is silently dropped by the router")
	assert.Equal(t, fmt.Sprintf(failureReplyWithCauseFormat, injected), got.Msg.Text,
		"the failure reply must embed the root cause")

	assert.Equal(t, minWordAccumulation, *mr.accumulationLim,
		"a failed turn must not reset the accumulation limit")
	assert.Equal(t, before, *mr.lastAnswer, "a failed turn must not advance lastAnswer")
}

// Pin 2: a cron handler failure is log-only - zero offers, no resets, no
// failure carriage, error surfaced.
func TestMsgRuler_CronFailure_LogOnly_NoOfferNoReset(t *testing.T) {
	const chatID = int64(880211)
	injected := errors.New("cron backend exploded")
	withFakeHandler(t, &fakeHandler{replyFunc: func(_ context.Context, _ int64, _ *models.Carriage) (*models.Carriage, error) {
		return nil, injected
	}})

	fq := &fakeQueue{}
	mr := newDispatchMR(t, chatID, dispatchCarriage(chatID, models.MsgTypeCron), fq)
	before := *mr.lastAnswer

	err := mr.msgRuler(t.Context())

	require.Error(t, err)
	assert.ErrorIs(t, err, injected)

	assert.Equal(t, 0, fq.offers(), "cron failures offer nothing: no user is waiting")
	assert.Equal(t, minWordAccumulation, *mr.accumulationLim,
		"a failed cron turn must not reset the accumulation limit")
	assert.Equal(t, before, *mr.lastAnswer)
}

// Pin 3: a cron sentinel answer keeps its success resets - the suppression
// path is an intentional silent success, not a failure.
func TestMsgRuler_CronSentinelSuccess_KeepsResets(t *testing.T) {
	const chatID = int64(880212)
	silent := &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeCron,
		Msg:     models.NewMessage(true, 0, "", "assistant", silentOutputToken, "", ""),
	}
	withFakeHandler(t, &fakeHandler{replyFunc: func(_ context.Context, _ int64, _ *models.Carriage) (*models.Carriage, error) {
		return silent, nil
	}})

	fq := &fakeQueue{}
	mr := newDispatchMR(t, chatID, dispatchCarriage(chatID, models.MsgTypeCron), fq)

	require.NoError(t, mr.msgRuler(t.Context()))

	assert.Equal(t, 0, fq.offers(), "the sentinel answer is suppressed, not offered")
	assert.Equal(t, maxWordAccumulation, *mr.accumulationLim,
		"an intentional silent success keeps its resets")
	assert.WithinDuration(t, time.Now(), *mr.lastAnswer, time.Minute)
}

// Pin 4: the queue library's full sentinel translates to the package's
// internal ErrQueueFull.
func TestSendResponseToQueue_TranslatesDependencySentinel(t *testing.T) {
	const chatID = int64(880213)
	fq := &fakeQueue{offerErr: queue.ErrQueueIsFull}
	mr := &MessageRuler{
		chatID: chatID,
		queue:  &queuepool.ChatQueue{Outputs: fq},
	}

	err := mr.sendResponseToQueue(t.Context(), &models.Carriage{ChatID: chatID})

	require.Error(t, err)
	assert.ErrorIs(t, err, ErrQueueFull,
		"the dependency sentinel must translate to the internal sentinel")
	assert.Equal(t, ErrQueueFull, err, "the translation is exact, not a wrap")
}

// Pin 5: dispatch without a configured handler errors instead of panicking.
func TestResolveHandler_MissingConfig_Errors(t *testing.T) {
	prev := GetConsumerConfig()
	t.Cleanup(func() { SetConsumerConfig(prev) })

	SetConsumerConfig(nil)
	_, err := resolveHandler()
	require.Error(t, err, "nil config must produce an actionable error")
	assert.Contains(t, err.Error(), "handler")

	SetConsumerConfig(&ConsumerConfig{})
	_, err = resolveHandler()
	require.Error(t, err, "a nil handler must produce an actionable error")
	assert.Contains(t, err.Error(), "handler")

	h := &fakeHandler{}
	SetConsumerConfig(&ConsumerConfig{Handler: h})
	got, err := resolveHandler()
	require.NoError(t, err)
	assert.Same(t, h, got)
}

// Mention shares the reply branch, but its dispatch case must be exercised
// on its own: the cause-embedding failure carriage and the no-reset
// contract apply identically.
func TestMsgRuler_MentionFailure_CauseEmbeddedInReply(t *testing.T) {
	const chatID = int64(880216)
	injected := errors.New("mention backend exploded with internal detail")
	withFakeHandler(t, &fakeHandler{replyFunc: func(_ context.Context, _ int64, _ *models.Carriage) (*models.Carriage, error) {
		return nil, injected
	}})

	fq := &fakeQueue{}
	mr := newDispatchMR(t, chatID, dispatchCarriage(chatID, models.MsgTypeMention), fq)
	before := *mr.lastAnswer

	err := mr.msgRuler(t.Context())

	require.Error(t, err)
	assert.ErrorIs(t, err, injected)
	assert.Equal(t, 1, fq.offers())
	require.Len(t, fq.offered, 1)
	assert.Equal(t, models.MsgTypeReplyResponse, fq.offered[0].MsgType)
	require.NotNil(t, fq.offered[0].Msg)
	assert.Equal(t, fmt.Sprintf(failureReplyWithCauseFormat, injected), fq.offered[0].Msg.Text,
		"the failure reply must embed the root cause")
	assert.Equal(t, minWordAccumulation, *mr.accumulationLim)
	assert.Equal(t, before, *mr.lastAnswer)
}

// A private-turn handler failure surfaces the error and offers nothing.
func TestMsgRuler_PrivateFailure_NoOfferErrorSurfaced(t *testing.T) {
	const chatID = int64(880217)
	injected := errors.New("immediate backend exploded")
	withFakeHandler(t, &fakeHandler{immediateFunc: func(_ context.Context, _ int64, _ *models.Carriage) (*models.Carriage, error) {
		return nil, injected
	}})

	fq := &fakeQueue{}
	mr := newDispatchMR(t, chatID, dispatchCarriage(chatID, models.MsgTypePrivate), fq)
	before := *mr.lastAnswer

	err := mr.msgRuler(t.Context())

	require.Error(t, err)
	assert.ErrorIs(t, err, injected)
	assert.Equal(t, 0, fq.offers(), "a failed private turn offers nothing")
	assert.Equal(t, minWordAccumulation, *mr.accumulationLim)
	assert.Equal(t, before, *mr.lastAnswer)
}

// A reply handler returning (nil, nil) is a contract violation classified
// as a failed turn: one generic failure offer, "no carriage" error, no
// resets.
func TestMsgRuler_ReplyNilReturn_GenericFailureOffered(t *testing.T) {
	const chatID = int64(880218)
	withFakeHandler(t, &fakeHandler{replyFunc: func(_ context.Context, _ int64, _ *models.Carriage) (*models.Carriage, error) {
		return nil, nil //nolint:nilnil // the case under test: a nil handler return is a failed turn
	}})

	fq := &fakeQueue{}
	mr := newDispatchMR(t, chatID, dispatchCarriage(chatID, models.MsgTypeReply), fq)
	before := *mr.lastAnswer

	err := mr.msgRuler(t.Context())

	require.Error(t, err, "a (nil, nil) reply return is a failed turn")
	assert.Contains(t, err.Error(), "no carriage")
	assert.Equal(t, 1, fq.offers())
	require.Len(t, fq.offered, 1)
	// nil cause keeps the generic text: no error object exists on this path
	assert.Equal(t, genericFailureReplyText, fq.offered[0].Msg.Text)
	assert.Equal(t, minWordAccumulation, *mr.accumulationLim)
	assert.Equal(t, before, *mr.lastAnswer)
}

// A wrapped handler error surfaces only its deepest cause in the failure
// reply: the wrapper chain stays in the log, the user sees the root.
func TestMsgRuler_ReplyFailure_RootCauseOnly_NoWrapperText(t *testing.T) {
	const chatID = int64(880220)
	withFakeHandler(t, &fakeHandler{replyFunc: func(_ context.Context, _ int64, _ *models.Carriage) (*models.Carriage, error) {
		return nil, fmt.Errorf("outer wrap: %w", errors.New("inner cause"))
	}})

	fq := &fakeQueue{}
	mr := newDispatchMR(t, chatID, dispatchCarriage(chatID, models.MsgTypeReply), fq)

	err := mr.msgRuler(t.Context())

	require.Error(t, err)
	assert.Equal(t, 1, fq.offers())
	require.Len(t, fq.offered, 1)
	require.NotNil(t, fq.offered[0].Msg)
	assert.Contains(t, fq.offered[0].Msg.Text, "inner cause",
		"the failure reply must embed the root cause")
	assert.NotContains(t, fq.offered[0].Msg.Text, "outer wrap",
		"wrapper text must not reach the user")
}

// rootCause contract: a plain error and a wrapped chain return the deepest
// error; a joined error has no single Unwrap chain and is shown as-is.
func TestRootCause(t *testing.T) {
	plain := errors.New("plain")
	wrapped := fmt.Errorf("outer: %w", fmt.Errorf("inner: %w", errors.New("root")))
	joined := errors.Join(errors.New("a"), errors.New("b"))

	assert.Equal(t, plain, rootCause(plain))
	assert.Equal(t, "root", rootCause(wrapped).Error())
	assert.Equal(t, joined, rootCause(joined),
		"a joined error stops the unwrap loop and is shown as-is")
}

// An accumulation-turn handler failure returns the error before any of the
// success-tail state resets run; nothing is offered.
func TestCheckAccumulation_AccumulationFailure_ErrorBeforeResets(t *testing.T) {
	const chatID = int64(880219)
	dbPath := filepath.Join(t.TempDir(), "dispatch_accum.db")
	repo, repoErr := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, repoErr)
	t.Cleanup(repo.Close)

	bucketAny, bucketErr := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, bucketErr)
	require.NoError(t, bucketAny.StoreMessages("accumulation", []models.Message{
		{Role: "user", Username: "tester", Text: "plenty of accumulated words here"},
	}))

	injected := errors.New("accumulation backend exploded")
	withFakeHandler(t, &fakeHandler{accumulationFunc: func(_ context.Context, _ int64) (*models.Carriage, error) {
		return nil, injected
	}})
	// The accumulation read needs the real repository on the same config.
	GetConsumerConfig().Repository = repo

	fq := &fakeQueue{}
	lim := new(int64)
	*lim = 1 // any non-empty accumulation crosses the threshold
	la := time.Now().Add(-2 * time.Hour)
	mr := &MessageRuler{
		chatID:          chatID,
		accumulationLim: lim,
		lastAnswer:      &la,
		triggerCh:       make(chan struct{}, 1),
		backoff:         backoff.NewExponentialBackOff(),
		queue:           &queuepool.ChatQueue{Outputs: fq},
	}

	err := mr.checkAccumulation(t.Context())

	require.Error(t, err)
	assert.ErrorIs(t, err, injected, "the handler error surfaces")
	assert.Equal(t, 0, fq.offers(), "a failed accumulation turn offers nothing")
	assert.Equal(t, int64(1), *mr.accumulationLim,
		"the error must return before the success-tail limit reset")
	assert.Equal(t, la, *mr.lastAnswer,
		"the error must return before the success-tail lastAnswer reset")
}
