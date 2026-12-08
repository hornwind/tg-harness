package worker

import (
	"context"
	"errors"
	"testing"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/ai/steering"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/require"
)

func TestSteeringEligibility(t *testing.T) {
	for _, typ := range []models.MsgType{models.MsgTypePrivate, models.MsgTypeMention, models.MsgTypeReply} {
		t.Run(string(typ), func(t *testing.T) {
			const chatID int64 = 1701
			input := dispatchCarriage(chatID, typ)
			mr := newDispatchMR(t, chatID, input, &fakeQueue{})
			bound, _ := mr.steeringContext(t.Context())
			_, poll := steering.Consume(bound)
			got, err := poll(t.Context(), func(*models.Carriage) bool { return false })
			require.NoError(t, err)
			require.Nil(t, got)
			require.Equal(t, 1, mr.queue.Inputs.Size())
			got, err = poll(t.Context(), func(*models.Carriage) bool { return true })
			require.NoError(t, err)
			require.Equal(t, []*models.Carriage{input}, got)
		})
	}
}

func TestSteeringSoleReaderWithConcurrentProducer(t *testing.T) {
	const chatID int64 = 1702
	fq := &fakeQueue{}
	mr := newDispatchMR(t, chatID, dispatchCarriage(chatID, models.MsgTypeCommand), fq)
	barrier := dispatchCarriage(chatID, models.MsgTypeCommand)
	first := dispatchCarriage(chatID, models.MsgTypeReply)
	mr.queue.Inputs = queue.NewBlocking([]*models.Carriage{barrier, first}, queue.WithCapacity(8))
	bound, finish := mr.steeringContext(t.Context())
	masked, poll := steering.Consume(bound)
	_, nested := steering.Consume(masked)
	require.Nil(t, nested)
	accept := func(*models.Carriage) bool { return true }
	got, err := poll(t.Context(), accept)
	require.NoError(t, err)
	require.Nil(t, got)
	head, err := mr.queue.Inputs.Get()
	require.NoError(t, err)
	require.Same(t, barrier, head)
	peeked := make(chan struct{})
	offerResult := make(chan error, 1)
	later := dispatchCarriage(chatID, models.MsgTypePrivate)
	go func() {
		<-peeked
		offerResult <- mr.queue.Inputs.Offer(later)
	}()
	got, err = poll(t.Context(), func(*models.Carriage) bool {
		// The reader has peeked but not removed its head while the producer appends.
		close(peeked)
		require.NoError(t, <-offerResult)
		return true
	})
	require.NoError(t, err)
	require.Equal(t, []*models.Carriage{first}, got)
	require.Equal(t, 1, mr.queue.Inputs.Size())
	got, err = poll(t.Context(), accept)
	require.NoError(t, err)
	require.Equal(t, []*models.Carriage{later}, got, "the next injection must include later arrivals")
	require.True(t, mr.queue.Inputs.IsEmpty())
	cause := errors.New("model failed")
	require.ErrorIs(t, finish(cause), cause)
	require.Len(t, fq.offered, 2)
	require.Equal(t, first.ReplyTo, fq.offered[0].ReplyTo)
}

func TestSteeringBatchStopsBeforeBlocker(t *testing.T) {
	for _, kind := range []string{"image", "file", "sticker", "related_sticker", "command", "accumulation"} {
		t.Run(kind, func(t *testing.T) {
			const chatID int64 = 1705
			first := dispatchCarriage(chatID, models.MsgTypePrivate)
			second := dispatchCarriage(chatID, models.MsgTypeMention)
			barrier := dispatchCarriage(chatID, models.MsgTypeReply)
			suffix := dispatchCarriage(chatID, models.MsgTypePrivate)
			switch kind {
			case "image":
				barrier.Images = []string{"queued.png"}
			case "file":
				barrier.Files = []string{"queued.txt"}
			case "sticker":
				barrier.Sticker = &models.StickerMetadata{UniqueID: "queued"}
			case "related_sticker":
				barrier.RelatedSticker = &models.StickerMetadata{UniqueID: "queued"}
			case "command":
				barrier.MsgType = models.MsgTypeCommand
			}
			mr := newDispatchMR(t, chatID, first, &fakeQueue{})
			mr.queue.Inputs = queue.NewBlocking([]*models.Carriage{first, second, barrier, suffix}, queue.WithCapacity(8))
			bound, _ := mr.steeringContext(t.Context())
			_, poll := steering.Consume(bound)
			batch, err := poll(t.Context(), func(c *models.Carriage) bool {
				return kind != "accumulation" || c != barrier
			})
			require.NoError(t, err)
			require.Equal(t, []*models.Carriage{first, second}, batch)
			head, err := mr.queue.Inputs.Get()
			require.NoError(t, err)
			require.Same(t, barrier, head)
			head, err = mr.queue.Inputs.Get()
			require.NoError(t, err)
			require.Same(t, suffix, head)
		})
	}
}

func TestSteeringCanceledLeavesQueue(t *testing.T) {
	const chatID int64 = 1703
	mr := newDispatchMR(t, chatID, dispatchCarriage(chatID, models.MsgTypePrivate), &fakeQueue{})
	bound, _ := mr.steeringContext(t.Context())
	_, poll := steering.Consume(bound)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	_, err := poll(ctx, func(*models.Carriage) bool { return true })
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, 1, mr.queue.Inputs.Size())
}

type cancelAfterGetQueue struct {
	queue.Queue[*models.Carriage]
	cancel context.CancelFunc
}

func (q *cancelAfterGetQueue) Get() (*models.Carriage, error) {
	c, err := q.Queue.Get()
	if err == nil {
		q.cancel()
	}
	return c, err
}

func TestSteeringCanceledAfterGetRemainsOwned(t *testing.T) {
	const chatID int64 = 1704
	input := dispatchCarriage(chatID, models.MsgTypeReply)
	outputs := &fakeQueue{}
	mr := newDispatchMR(t, chatID, input, outputs)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	mr.queue.Inputs = &cancelAfterGetQueue{Queue: mr.queue.Inputs, cancel: cancel}
	bound, finish := mr.steeringContext(ctx)
	_, poll := steering.Consume(bound)
	got, err := poll(ctx, func(*models.Carriage) bool { return true })
	require.NoError(t, err)
	require.Equal(t, []*models.Carriage{input}, got)
	require.ErrorIs(t, ctx.Err(), context.Canceled)
	require.ErrorIs(t, finish(ctx.Err()), context.Canceled)
	require.True(t, mr.queue.Inputs.IsEmpty(), "owned canceled input must not be replayed")
	require.Empty(t, outputs.offered, "shutdown logs the owned drop rather than sending on canceled context")
}
