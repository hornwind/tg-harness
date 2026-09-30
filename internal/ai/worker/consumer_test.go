package worker

import (
	"strconv"
	"testing"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Messages with MsgTypeGroup fall through the msgRuler switch to the
// accumulation path. With consumerConfig set to nil, accumulationMessage
// returns nil immediately and the msghandler singleton is never called,
// so no real LLM is needed. Trigger channels use the production shape
// (capacity one): the wake-up send coalesces by dropping, so a full
// channel must never block msgRuler.

// withNilConsumerConfig saves the current consumer config, sets it to nil
// for the duration of the subtest, and restores it on cleanup. A nil
// config makes accumulationMessage a no-op so no repository is needed.
func withNilConsumerConfig(t *testing.T) {
	t.Helper()
	prev := GetConsumerConfig()
	SetConsumerConfig(nil)
	t.Cleanup(func() { SetConsumerConfig(prev) })
}

func TestMsgRuler_MessagesTotalIncrementsPerMessage(t *testing.T) {
	const chatID = int64(880099)
	chatIDStr := strconv.FormatInt(chatID, 10)
	const msgType = models.MsgTypeGroup
	const numMessages = 5

	carriages := make([]*models.Carriage, 0, numMessages)
	for i := range numMessages {
		carriages = append(carriages, &models.Carriage{
			MsgType: msgType,
			ChatID:  chatID,
			Msg:     models.NewMessage(false, i, "tester", "user", "hello", "", ""),
		})
	}

	mr := &MessageRuler{
		chatID:    chatID,
		triggerCh: make(chan struct{}, 1),
		queue: &queuepool.ChatQueue{
			Inputs:  queue.NewBlocking(carriages, queue.WithCapacity(numMessages)),
			Outputs: &fakeQueue{},
		},
	}
	withNilConsumerConfig(t)

	before := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chatIDStr, string(msgType)))

	for range numMessages {
		require.NoError(t, mr.msgRuler(t.Context()))
	}

	after := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chatIDStr, string(msgType)))
	assert.Equal(t, float64(numMessages), after-before,
		"counter must increment exactly once per dequeued message")
}

func TestMsgRuler_MessagesTotalDistinctSeriesByMsgType(t *testing.T) {
	const chatID = int64(880100)
	chatIDStr := strconv.FormatInt(chatID, 10)

	carriageGroup := &models.Carriage{
		MsgType: models.MsgTypeGroup,
		ChatID:  chatID,
		Msg:     models.NewMessage(false, 1, "tester", "user", "a", "", ""),
	}
	carriageSuper := &models.Carriage{
		MsgType: models.MsgTypeSupergroup,
		ChatID:  chatID,
		Msg:     models.NewMessage(false, 2, "tester", "user", "b", "", ""),
	}

	mr := &MessageRuler{
		chatID:    chatID,
		triggerCh: make(chan struct{}, 1),
		queue: &queuepool.ChatQueue{
			Inputs:  queue.NewBlocking([]*models.Carriage{carriageGroup, carriageSuper}, queue.WithCapacity(2)),
			Outputs: &fakeQueue{},
		},
	}
	withNilConsumerConfig(t)

	beforeGroup := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chatIDStr, string(models.MsgTypeGroup)))
	beforeSuper := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chatIDStr, string(models.MsgTypeSupergroup)))

	require.NoError(t, mr.msgRuler(t.Context()))
	require.NoError(t, mr.msgRuler(t.Context()))

	afterGroup := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chatIDStr, string(models.MsgTypeGroup)))
	afterSuper := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chatIDStr, string(models.MsgTypeSupergroup)))

	assert.Equal(t, float64(1), afterGroup-beforeGroup, "group series must get exactly one increment")
	assert.Equal(t, float64(1), afterSuper-beforeSuper, "supergroup series must get exactly one increment")
}

func TestMsgRuler_MessagesTotalDistinctSeriesByChatID(t *testing.T) {
	const chat1 = int64(880101)
	const chat2 = int64(880102)
	chat1Str := strconv.FormatInt(chat1, 10)
	chat2Str := strconv.FormatInt(chat2, 10)
	const msgType = models.MsgTypeGroup

	mkMR := func(chatID int64) *MessageRuler {
		return &MessageRuler{
			chatID:    chatID,
			triggerCh: make(chan struct{}, 1),
			queue: &queuepool.ChatQueue{
				Inputs: queue.NewBlocking(
					[]*models.Carriage{{
						MsgType: msgType,
						ChatID:  chatID,
						Msg:     models.NewMessage(false, 1, "u", "user", "x", "", ""),
					}},
					queue.WithCapacity(1),
				),
				Outputs: &fakeQueue{},
			},
		}
	}

	mr1 := mkMR(chat1)
	mr2 := mkMR(chat2)
	withNilConsumerConfig(t)

	before1 := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chat1Str, string(msgType)))
	before2 := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chat2Str, string(msgType)))

	require.NoError(t, mr1.msgRuler(t.Context()))
	require.NoError(t, mr2.msgRuler(t.Context()))

	after1 := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chat1Str, string(msgType)))
	after2 := testutil.ToFloat64(metrics.MessagesTotal.WithLabelValues(chat2Str, string(msgType)))

	assert.Equal(t, float64(1), after1-before1, "chat1 series must get exactly one increment")
	assert.Equal(t, float64(1), after2-before2, "chat2 series must get exactly one increment")
}
