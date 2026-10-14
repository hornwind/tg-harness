package metrics

import (
	"fmt"

	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/prometheus/client_golang/prometheus"
)

// QueueKind is the label type for the "queue" dimension of chat_queue_length.
type QueueKind string

const (
	// QueueKindInputs labels the pending AI-turn backlog queue.
	QueueKindInputs QueueKind = "inputs"
	// QueueKindOutputs labels the pending delivery carriage queue,
	// which also carries notifier typing refreshes.
	QueueKindOutputs QueueKind = "outputs"
)

// QueueDepths is one chat's queue depths at a single instant.
type QueueDepths struct {
	Inputs  int
	Outputs int
}

// QueueDepthProvider snapshots per-chat queue depths at scrape time.
// Returning an error degrades the scrape to "no queue series", never to a
// scrape failure. The production provider cannot currently fail; the error
// channel exists so a future failure mode has an honest place to go.
type QueueDepthProvider func() (map[int64]QueueDepths, error)

const chatQueueLengthHelp = "Current carriages pending in a chat's queue (inputs: pending AI-turn backlog; outputs: pending delivery carriages, includes typing refreshes)"

type queueLengthCollector struct {
	provider QueueDepthProvider
	desc     *prometheus.Desc
}

// NewQueueLengthCollector builds the scrape-time queue depth collector.
// It panics when provider is nil: a missing provider is a wiring bug that
// must stop startup loudly, not a runtime condition to handle.
func NewQueueLengthCollector(provider QueueDepthProvider) prometheus.Collector {
	if provider == nil {
		panic("metrics: queue length collector requires a non-nil depth provider")
	}
	return &queueLengthCollector{
		provider: provider,
		desc: prometheus.NewDesc(
			"chat_queue_length",
			chatQueueLengthHelp,
			[]string{"chat_id", "queue"},
			nil,
		),
	}
}

func (c *queueLengthCollector) Describe(ch chan<- *prometheus.Desc) {
	ch <- c.desc
}

func (c *queueLengthCollector) Collect(ch chan<- prometheus.Metric) {
	depths, err := c.provider()
	if err != nil {
		logging.GetLogger().
			WithString("component", "metrics").
			WithString("metric", "chat_queue_length").
			WithError(err).
			Warn("queue depth snapshot failed, no queue series emitted this scrape")
		return
	}
	// A series exists only while its queue is non-empty; zero depths emit
	// nothing, so empty queues leave no stale zero samples behind.
	for chatID, d := range depths {
		if d.Inputs > 0 {
			ch <- prometheus.MustNewConstMetric(
				c.desc, prometheus.GaugeValue, float64(d.Inputs),
				fmt.Sprintf("%d", chatID), string(QueueKindInputs),
			)
		}
		if d.Outputs > 0 {
			ch <- prometheus.MustNewConstMetric(
				c.desc, prometheus.GaugeValue, float64(d.Outputs),
				fmt.Sprintf("%d", chatID), string(QueueKindOutputs),
			)
		}
	}
}

// RegisterQueueMetrics registers the queue depth collector on the default
// registry, the same registry the promauto vars and the metrics server use.
// It panics on duplicate registration (fail-fast) and must be called exactly
// once per process, by the router's Run method.
func RegisterQueueMetrics(provider QueueDepthProvider) {
	prometheus.MustRegister(NewQueueLengthCollector(provider))
}
