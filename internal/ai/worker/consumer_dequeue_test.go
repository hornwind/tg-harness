package worker

import (
	"context"
	"strconv"
	"testing"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/require"
)

// cancelingInputs is an Inputs fake with exactly one item whose Get flips the
// context to canceled before handing the item over: the deterministic
// mid-dequeue cancellation point (the precheck passed a live context, the
// ownership check sees a dead one).
type cancelingInputs struct {
	cancel context.CancelFunc
	item   *models.Carriage
	gets   int
}

func (c *cancelingInputs) Get() (*models.Carriage, error) {
	c.gets++
	if c.cancel != nil {
		c.cancel()
		c.cancel = nil
	}
	if c.item == nil {
		return nil, queue.ErrNoElementsAvailable
	}
	item := c.item
	c.item = nil
	return item, nil
}

func (c *cancelingInputs) Offer(*models.Carriage) error    { panic("unused") }
func (c *cancelingInputs) Reset()                          { panic("unused") }
func (c *cancelingInputs) Contains(*models.Carriage) bool  { panic("unused") }
func (c *cancelingInputs) Peek() (*models.Carriage, error) { panic("unused") }
func (c *cancelingInputs) Size() int                       { return 0 }
func (c *cancelingInputs) IsEmpty() bool                   { return true }
func (c *cancelingInputs) Iterator() <-chan *models.Carriage {
	panic("unused")
}
func (c *cancelingInputs) Clear() []*models.Carriage { panic("unused") }

func dequeueCarriage(chatID int64, id int, text string) *models.Carriage {
	return &models.Carriage{
		MsgType: models.MsgTypeGroup,
		ChatID:  chatID,
		Msg:     models.NewMessage(false, id, "tester", "user", text, "", ""),
	}
}

// An already-canceled context must leave the queue untouched: the
// cancellation precheck runs before the queue is read.
func TestConsumeMessage_CanceledCtx_QueueUnchanged(t *testing.T) {
	const chatID = int64(880140)
	inputs := queue.NewBlocking(
		[]*models.Carriage{dequeueCarriage(chatID, 1, "head")},
		queue.WithCapacity(1),
	)
	cq := &queuepool.ChatQueue{Inputs: inputs, Outputs: &fakeQueue{}}

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	carriage, err := consumeMessageWithContext(ctx, cq)
	require.Error(t, err)
	require.Nil(t, carriage)
	require.Equal(t, 1, inputs.Size(),
		"an already-canceled context must not remove the queued item")
}

// A live context dequeues exactly the head item, once per call.
func TestConsumeMessage_LiveCtx_DequeuesHead(t *testing.T) {
	const chatID = int64(880141)
	head := dequeueCarriage(chatID, 1, "head")
	second := dequeueCarriage(chatID, 2, "second")
	inputs := queue.NewBlocking([]*models.Carriage{head, second}, queue.WithCapacity(2))
	cq := &queuepool.ChatQueue{Inputs: inputs, Outputs: &fakeQueue{}}

	got, err := consumeMessageWithContext(t.Context(), cq)
	require.NoError(t, err)
	require.Same(t, head, got, "the head item must come out first")
	require.Equal(t, 1, inputs.Size())

	got, err = consumeMessageWithContext(t.Context(), cq)
	require.NoError(t, err)
	require.Same(t, second, got)
	require.Equal(t, 0, inputs.Size())
}

// A context canceled mid-dequeue leaves the removed item owned by this
// consumer, which drops it explicitly. The drop is observed through the
// per-dequeue metrics counter: the ownership branch returns before the
// counter block, so a dropped item is not counted as consumed (and never
// flows into the accumulation path).
func TestMsgRuler_CtxCanceledAfterDequeue_ItemOwned(t *testing.T) {
	withNilConsumerConfig(t)

	const chatID = int64(880142)
	const msgType = models.MsgTypeGroup
	chatIDStr := strconv.FormatInt(chatID, 10)

	ctx, cancel := context.WithCancel(t.Context())
	inputs := &cancelingInputs{
		cancel: cancel,
		item:   dequeueCarriage(chatID, 1, "owned"),
	}
	mr := &MessageRuler{
		chatID:    chatID,
		triggerCh: make(chan struct{}, 1),
		queue:     &queuepool.ChatQueue{Inputs: inputs, Outputs: &fakeQueue{}},
	}

	before := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chatIDStr, string(msgType)))

	require.NoError(t, mr.msgRuler(ctx))

	after := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chatIDStr, string(msgType)))
	require.Equal(t, before, after,
		"a dropped-on-cancel item must not be counted as consumed")
	require.Equal(t, 1, inputs.gets, "exactly one dequeue attempt must happen")
}
