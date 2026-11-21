package tgrouter

import (
	"strings"
	"sync"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
)

// queueCapacity mirrors queuepool.defaultCapacity; the pool does not
// export it and must not gain an accessor for a test.
const queueCapacity = 128

// Depths enqueued into the real pool surface as exact series through
// the production provider.
func TestQueueMetricsWiring_ScrapeReflectsRealPoolDepths(t *testing.T) {
	const chatID = int64(-9210000001)
	cq := queuepool.GetQueuePool().GetChatQueue(chatID)

	for range 3 {
		require.NoError(t, cq.Inputs.Offer(&models.Carriage{ChatID: chatID}))
	}
	for range 2 {
		require.NoError(t, cq.Outputs.Offer(&models.Carriage{ChatID: chatID}))
	}

	collector := metrics.NewQueueLengthCollector(queueDepthSnapshot)
	expected := `# HELP chat_queue_length Current carriages pending in a chat's queue (inputs: pending AI-turn backlog; outputs: pending delivery carriages, includes typing refreshes)
# TYPE chat_queue_length gauge
chat_queue_length{chat_id="-9210000001",queue="inputs"} 3
chat_queue_length{chat_id="-9210000001",queue="outputs"} 2
`
	require.NoError(t,
		testutil.CollectAndCompare(collector, strings.NewReader(expected), "chat_queue_length"))
}

// Concurrent Offer/Get churn during Collect is race-free and every
// observed depth stays within [0, queueCapacity].
func TestQueueMetricsWiring_ConcurrentOfferGet_DuringCollect(t *testing.T) {
	const chatID = int64(-9210000002)
	cq := queuepool.GetQueuePool().GetChatQueue(chatID)

	collector := metrics.NewQueueLengthCollector(queueDepthSnapshot)
	reg := prometheus.NewPedanticRegistry()
	reg.MustRegister(collector)

	// Writers and readers on both queues; Offer ignores ErrQueueIsFull and
	// Get ignores ErrNoElementsAvailable: the point is churn, not delivery.
	// A returned Offer proves its queue non-empty (success appends, full
	// means capacity), and until the readers start nothing can drain it,
	// so the first gather below observes the chat's series deterministically
	// instead of racing the churn goroutines' scheduling.
	firstOfferDone := make(chan struct{})
	signalFirstOffer := sync.OnceFunc(func() { close(firstOfferDone) })

	var writers, readers sync.WaitGroup
	for range 2 {
		writers.Go(func() {
			for range 2000 {
				_ = cq.Inputs.Offer(&models.Carriage{ChatID: chatID})
				signalFirstOffer()
			}
		})
		writers.Go(func() {
			for range 2000 {
				_ = cq.Outputs.Offer(&models.Carriage{ChatID: chatID})
				signalFirstOffer()
			}
		})
	}
	<-firstOfferDone

	var observed []float64
	gather := func() {
		families, err := reg.Gather()
		require.NoError(t, err)
		for _, mf := range families {
			if mf.GetName() != "chat_queue_length" {
				continue
			}
			for _, m := range mf.GetMetric() {
				for _, lp := range m.GetLabel() {
					if lp.GetName() == "chat_id" && lp.GetValue() == "-9210000002" {
						observed = append(observed, m.GetGauge().GetValue())
					}
				}
			}
		}
	}
	gather()

	// Readers join after the guaranteed observation, so every remaining
	// gather runs while Offer and Get churn both queues concurrently.
	for range 2 {
		readers.Go(func() {
			for range 2000 {
				_, _ = cq.Inputs.Get()
			}
		})
		readers.Go(func() {
			for range 2000 {
				_, _ = cq.Outputs.Get()
			}
		})
	}
	for range 299 {
		gather()
	}
	writers.Wait()
	readers.Wait()

	require.NotEmpty(t, observed, "the churn chat must have produced at least one series observation")
	for _, v := range observed {
		assert.GreaterOrEqual(t, v, float64(0))
		assert.LessOrEqual(t, v, float64(queueCapacity))
	}
}
