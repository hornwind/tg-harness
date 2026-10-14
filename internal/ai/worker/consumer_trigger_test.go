package worker

import (
	"context"
	"testing"
	"time"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/stretchr/testify/require"
)

// The trigger channel has exactly one producer (msgRuler's own wake-up send)
// and exactly one receiver (the RunConsumer select loop - the same goroutine
// on the paths exercised here). These pins hold the channel to its production
// shape, capacity one with a nonblocking coalescing send, so a blocking send
// on a full channel fails fast instead of deadlocking the chat.

const triggerDeadline = 2 * time.Second

// runMsgRulerWithDeadline runs mr.msgRuler in a goroutine and fails the test
// when it does not return within the deadline. A blocking trigger send hangs
// forever; the deadline turns that deadlock into a test failure.
func runMsgRulerWithDeadline(t *testing.T, mr *MessageRuler, ctx context.Context) error {
	t.Helper()

	done := make(chan error, 1)
	go func() { done <- mr.msgRuler(ctx) }()

	select {
	case err := <-done:
		return err
	case <-time.After(triggerDeadline):
		t.Fatalf("msgRuler did not return within %s (blocked on the trigger send?)", triggerDeadline)
		return nil
	}
}

func newTriggerMR(chatID int64, triggerCh chan struct{}, carriages []*models.Carriage) *MessageRuler {
	return &MessageRuler{
		chatID:    chatID,
		triggerCh: triggerCh,
		queue: &queuepool.ChatQueue{
			Inputs:  queue.NewBlocking(carriages, queue.WithCapacity(len(carriages))),
			Outputs: &fakeQueue{},
		},
	}
}

func groupCarriage(chatID int64, id int, text string) *models.Carriage {
	return &models.Carriage{
		MsgType: models.MsgTypeGroup,
		ChatID:  chatID,
		Msg:     models.NewMessage(false, id, "tester", "user", text, "", ""),
	}
}

// A prefilled production-shaped trigger channel must not stop a second
// ordinary group message from completing msgRuler: the wake-up send has to
// coalesce (drop) instead of block, because this goroutine is the channel's
// only receiver.
func TestMsgRuler_TriggerSendDoesNotBlockOnFullChannel(t *testing.T) {
	withNilConsumerConfig(t)

	const chatID = int64(880120)
	triggerCh := make(chan struct{}, 1)
	triggerCh <- struct{}{} // a pending wake-up nobody has consumed yet

	mr := newTriggerMR(chatID, triggerCh, []*models.Carriage{
		groupCarriage(chatID, 1, "first"),
		groupCarriage(chatID, 2, "second"),
	})

	require.NoError(t, runMsgRulerWithDeadline(t, mr, t.Context()))
	require.NoError(t, runMsgRulerWithDeadline(t, mr, t.Context()))

	require.True(t, mr.queue.Inputs.IsEmpty(), "both queued messages must be dequeued")
}

// A dropped trigger is a safe no-op: with the channel already full the send
// coalesces away, msgRuler still returns nil, the message is still dequeued,
// and the channel holds exactly one pending wake-up, never more.
func TestMsgRuler_DroppedTriggerIsSafe(t *testing.T) {
	withNilConsumerConfig(t)

	const chatID = int64(880121)
	triggerCh := make(chan struct{}, 1)
	triggerCh <- struct{}{}

	mr := newTriggerMR(chatID, triggerCh, []*models.Carriage{
		groupCarriage(chatID, 1, "hello"),
	})

	require.NoError(t, runMsgRulerWithDeadline(t, mr, t.Context()))

	require.True(t, mr.queue.Inputs.IsEmpty(),
		"the message must be dequeued despite the dropped trigger")
	require.Len(t, triggerCh, 1, "the dropped send must not grow a full channel")
}

// An already-canceled context must leave msgRuler promptly: cancellation
// never blocks on the trigger path. The trigger channel starts empty; with
// the bare blocking send, a full channel would hang this dequeue path.
func TestMsgRuler_CanceledContextReturnsPromptly(t *testing.T) {
	withNilConsumerConfig(t)

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	const chatID = int64(880122)
	triggerCh := make(chan struct{}, 1)
	mr := newTriggerMR(chatID, triggerCh, []*models.Carriage{
		groupCarriage(chatID, 1, "hello"),
	})

	require.NoError(t, runMsgRulerWithDeadline(t, mr, ctx))
}
