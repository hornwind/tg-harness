package metrics

import (
	"sync/atomic"
	"time"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/promauto"
)

var GraphMemoryJournalEventsTotal = promauto.NewCounterVec(prometheus.CounterOpts{
	Name: "graph_memory_journal_events_total",
	Help: "Committed durable journal transitions and admission quota throttling events.",
}, []string{"event"})

var GraphMemoryJournalErrorsTotal = promauto.NewCounterVec(prometheus.CounterOpts{
	Name: "graph_memory_journal_errors_total",
	Help: "Journal storage and snapshot errors by operation.",
}, []string{"operation"})

var GraphMemoryJobDurationSeconds = promauto.NewHistogramVec(prometheus.HistogramOpts{
	Name:    "graph_memory_job_duration_seconds",
	Help:    "Elapsed time from durable creation to an actual engine attempt or committed final disposition.",
	Buckets: []float64{0.1, 0.5, 1, 5, 15, 30, 60, 120, 300, 900, 1800, 3600, 21600, 86400},
}, []string{"phase", "result"})

var GraphMemoryJournalResidenceSeconds = promauto.NewHistogram(prometheus.HistogramOpts{
	Name:    "graph_memory_journal_residence_seconds",
	Help:    "Time from row creation to confirmed physical deletion, observed once per removed row with a reliable creation timestamp.",
	Buckets: []float64{0.1, 0.5, 1, 5, 15, 30, 60, 120, 300, 900, 1800, 3600, 21600, 86400, 604800, 2592000},
})

// JournalStateSnapshot holds one state's aggregate; Ages counts only reliable timestamps.
type JournalStateSnapshot struct {
	Rows, Ages    int
	Min, Sum, Max float64
}

// JournalSnapshot contains no row identifiers or content. Publishers relinquish ownership.
type JournalSnapshot struct {
	States    map[string]JournalStateSnapshot
	Capacity  int
	Timestamp time.Time
}

type journalCollector struct {
	snapshot                       atomic.Pointer[JournalSnapshot]
	rows, capacity, age, timestamp *prometheus.Desc
}

func newJournalCollector() *journalCollector {
	return &journalCollector{
		rows:      prometheus.NewDesc("graph_memory_journal_rows", "Persisted journal rows by mutually exclusive state, including unreadable rows.", []string{"state"}, nil),
		capacity:  prometheus.NewDesc("graph_memory_journal_capacity", "Configured global retained journal row capacity; all persisted rows consume capacity.", nil, nil),
		age:       prometheus.NewDesc("graph_memory_journal_row_age_seconds", "Retained row age at the last successful snapshot, using only reliable creation timestamps.", []string{"state", "stat"}, nil),
		timestamp: prometheus.NewDesc("graph_memory_journal_snapshot_timestamp_seconds", "Unix timestamp of the last successful durable journal snapshot.", nil, nil),
	}
}

var graphMemoryJournal = newJournalCollector()

func init() { prometheus.MustRegister(graphMemoryJournal) }

// PublishJournalSnapshot atomically replaces the last successful snapshot.
// A nil snapshot clears data before a new service's first successful scan.
func PublishJournalSnapshot(snapshot *JournalSnapshot) { graphMemoryJournal.snapshot.Store(snapshot) }

func (c *journalCollector) Describe(ch chan<- *prometheus.Desc) {
	ch <- c.rows
	ch <- c.capacity
	ch <- c.age
	ch <- c.timestamp
}

func (c *journalCollector) Collect(ch chan<- prometheus.Metric) {
	s := c.snapshot.Load()
	if s == nil {
		return
	}
	ch <- prometheus.MustNewConstMetric(c.capacity, prometheus.GaugeValue, float64(s.Capacity))
	ch <- prometheus.MustNewConstMetric(c.timestamp, prometheus.GaugeValue, float64(s.Timestamp.UnixNano())/1e9)
	for _, state := range []string{"pending", "in_flight", "completed_cleanup", "failed", "needs_reconciliation", "unreadable"} {
		v := s.States[state]
		ch <- prometheus.MustNewConstMetric(c.rows, prometheus.GaugeValue, float64(v.Rows), state)
		if v.Ages == 0 {
			continue
		}
		ch <- prometheus.MustNewConstMetric(c.age, prometheus.GaugeValue, v.Min, state, "min")
		ch <- prometheus.MustNewConstMetric(c.age, prometheus.GaugeValue, v.Sum/float64(v.Ages), state, "mean")
		ch <- prometheus.MustNewConstMetric(c.age, prometheus.GaugeValue, v.Max, state, "max")
	}
}
